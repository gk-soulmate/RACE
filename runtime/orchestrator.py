from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

import RACE.core as race_core
from RACE.artifacts import HomographyArtifactLoader, Proposal
from RACE.core import tensor_to_bgr_image
from RACE.planning.no_dedup import build_no_dedup_clusters
from RACE.planning.race import (
    RaceProposalMatcher,
    build_compact_packing_plan,
    build_one_candidate_per_bin_plan,
    build_race_area_stats,
    build_ranked_candidates,
)
from RACE.planning.raw_proposal import (
    build_raw_proposal_area_stats,
    build_raw_proposal_plan,
)
from RACE.planning.regenhance_static import build_regenhance_static_plan
from RACE.runtime.gpu_pipeline import (
    DetectionRunner,
    blend_detect_frames,
    build_detect_targets,
    copy_detect_frames,
    detect_chunk_size as get_detect_chunk_size,
    run_detect_stage,
    run_sr_stage,
)
from RACE.runtime.output import write_runtime_outputs
from RACE.runtime.schemas import Cluster, PreparedGOP, RawGOPInput, WorkerGOPJob, build_runtime_stats_record
from RACE.runtime.timing import format_gop_summary as _format_gop_summary, nvtx_range
from RACE.runtime.workers import OnlineProposalGenerator, ProposalWorkerPool

RUNTIME_DEFAULT_CONFIG = {
    "cluster_min_f1": 0.5,
    "cluster_score_floor": 0.0,
}

RAW_BIN_AREA_640_360 = 640 * 360
RAW_BIN_AREA_256_256 = 256 * 256


def _bbox_area(bbox: tuple[int, int, int, int]) -> int:
    _, _, w, h = bbox
    return max(0, int(w)) * max(0, int(h))


def _estimate_bin_count(total_area: float, bin_area: int) -> int:
    if total_area <= 0:
        return 0
    return int(np.ceil(float(total_area) / float(bin_area)))


class ProposalMatcher(RaceProposalMatcher):
    """Runtime-compatible wrapper around the RACE cross-camera matcher."""

    def __init__(
        self,
        homography_loader: HomographyArtifactLoader,
        *,
        min_pair_f1: float = RUNTIME_DEFAULT_CONFIG["cluster_min_f1"],
        score_floor: float = RUNTIME_DEFAULT_CONFIG["cluster_score_floor"],
    ):
        super().__init__(
            homography_loader,
            cluster_cls=Cluster,
            min_pair_f1=min_pair_f1,
            score_floor=score_floor,
        )


class GOPOrchestrator:
    """Coordinates GOP proposal, CPU finalization, SR, blend, and detection."""

    def __init__(
        self,
        *,
        video_dir: str,
        matcher: ProposalMatcher,
        sr_model: Any,
        detector: Any,
        output_dir: str,
        proposal_generator: OnlineProposalGenerator,
        proposal_cache_path: str | None = None,
        gop: int = 30,
        max_sr_bins: int | None = 8,
        num_bins: int | None = None,
        sr_batch_latency_ms: dict[int, float] | None = None,
        sr_launch_policy: str = "exact",
        save_outputs: bool = True,
        detection_device: str | torch.device | None = None,
        sr_device: str | torch.device | None = None,
        cross_camera_dedup: bool = True,
        baseline_mode: str = "race",
        regenhance_mb_size: int = 16,
        regenhance_sr_batch_size: int = 4,
        detector_batch_size: int | None = None,
        latency_fps: float = 10.0,
        raw_budget_stats_path: str | None = None,
    ):
        self.video_dir = video_dir
        self.proposal_generator = proposal_generator
        self.proposal_cache_path = proposal_cache_path
        self.matcher = matcher
        self.sr_model = sr_model
        self.detector_runner = DetectionRunner(detector, device=detection_device)
        self.output_dir = output_dir
        self.gop = gop
        if num_bins is not None:
            max_sr_bins = num_bins
        self.max_sr_bins = max_sr_bins
        self.sr_batch_latency_ms = (
            {int(batch_size): float(latency) for batch_size, latency in sr_batch_latency_ms.items()}
            if sr_batch_latency_ms else None
        )
        if sr_launch_policy not in {"exact", "profile", "fixed8"}:
            raise ValueError(f"Unsupported SR launch policy: {sr_launch_policy}")
        self.sr_launch_policy = sr_launch_policy
        self.save_outputs = bool(save_outputs)
        self.sr_device = sr_device
        self.cross_camera_dedup = bool(cross_camera_dedup)
        if baseline_mode not in {
            "race",
            "object_no_cross_camera_dedup",
            "regenhance_static",
            "raw_proposal_sr",
            "race_no_compact_packing",
        }:
            raise ValueError(f"Unsupported baseline mode: {baseline_mode}")
        self.baseline_mode = baseline_mode
        self.regenhance_mb_size = int(regenhance_mb_size)
        self.regenhance_sr_batch_size = int(regenhance_sr_batch_size)
        self.raw_proposal_sr_batch_size = 8
        self.raw_budget_by_gop = self._load_raw_budget_by_gop(raw_budget_stats_path)
        if self.baseline_mode == "raw_proposal_sr" and not self.raw_budget_by_gop:
            raise ValueError(
                "raw_proposal_sr requires raw_budget_stats_path with Full RACE runtime_stats.json"
            )
        self.detector_batch_size = int(detector_batch_size) if detector_batch_size else None
        self.latency_fps = float(latency_fps)
        if proposal_generator is not None and proposal_generator.camera_ids:
            self.cameras = proposal_generator.camera_ids
        else:
            self.cameras = homography_loader_cameras(matcher.homography_loader)
        self._proposal_pool = (
            ProposalWorkerPool(
                self.cameras,
                video_dir=self.video_dir,
                cfg=self.proposal_generator.cfg,
                gop=self.gop,
            )
            if self.proposal_generator is not None
            else None
        )
        self._caps = None if self._proposal_pool is not None else self._open_captures()
        self._gop_counter = 0
        self.runtime_stats: list[dict[str, Any]] = []
        self.detection_records: list[dict[str, Any]] = []
        self.frame_latency_records: list[dict[str, Any]] = []

        if self.save_outputs:
            Path(os.path.join(output_dir, "visualizations")).mkdir(parents=True, exist_ok=True)
            Path(os.path.join(output_dir, "sr_bins")).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _single_view_clusters(frame_id: int, frame_props: dict[str, list[Proposal]]) -> list[Cluster]:
        return build_no_dedup_clusters(frame_id, frame_props, Cluster)

    @staticmethod
    def _load_raw_budget_by_gop(path: str | None) -> dict[int, int]:
        """Load Full RACE per-GOP placement counts for raw proposal SR."""

        if not path:
            return {}
        stats_path = Path(path)
        payload = json.loads(stats_path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"Expected runtime_stats list in {stats_path}")
        budget_by_gop: dict[int, int] = {}
        for row in payload:
            if not isinstance(row, dict) or "gop_index" not in row:
                continue
            budget = row.get("num_placements", row.get("placed_candidate_count"))
            if budget is None:
                continue
            budget_by_gop[int(row["gop_index"])] = max(0, int(budget))
        if not budget_by_gop:
            raise ValueError(f"No per-GOP placement budget found in {stats_path}")
        return budget_by_gop

    def _finalize_regenhance_static_raw_gop(self, raw: RawGOPInput) -> PreparedGOP:
        """Finalize a GOP with RegenHance-static MB selection and packing."""

        plan = build_regenhance_static_plan(
            frame_ids=raw.frame_ids,
            frames=raw.frames,
            proposals=raw.proposals,
            mb_size=self.regenhance_mb_size,
            sr_batch_size=self.regenhance_sr_batch_size,
        )

        match_time = 0.0
        ranking_time = float(plan.stats.get("ranking_seconds", 0.0))
        packing_time = float(plan.stats.get("packing_seconds", 0.0))
        finalize_seconds = ranking_time + packing_time
        cpu_stage_total = raw.decode_seconds + raw.proposal_seconds + finalize_seconds
        cpu_total = raw.collect_seconds + finalize_seconds

        candidate_area = sum(_bbox_area(candidate.orig_bbox) for candidate in plan.candidates)
        placed_region_area = sum(_bbox_area(placement.orig_bbox) for placement in plan.placements)
        deferred_candidate_area = sum(_bbox_area(candidate.orig_bbox) for candidate in plan.deferred_candidates)
        sr_canvas_pixels = len(plan.bins) * int(race_core.BIN_W) * int(race_core.BIN_H)
        area_stats = {
            "baseline_mode": self.baseline_mode,
            "cross_camera_dedup": False,
            "raw_proposal_count": raw.raw_proposal_count,
            "raw_proposal_area": raw.raw_proposal_area,
            "dedup_candidate_count": len(plan.candidates),
            "dedup_candidate_area": candidate_area,
            "placed_candidate_count": len(plan.placements),
            "placed_candidate_area": placed_region_area,
            "max_sr_bins": self.regenhance_sr_batch_size,
            "budget_selected_candidate_count": len(plan.selected_candidates),
            "budget_deferred_candidate_count": len(plan.deferred_candidates),
            "deferred_candidate_count": len(plan.deferred_candidates),
            "deferred_candidate_area": deferred_candidate_area,
            "opened_bin_count": len(plan.bins),
            "sr_canvas_pixels": sr_canvas_pixels,
            "placed_pixels": placed_region_area,
            "fill_ratio": (float(placed_region_area) / float(sr_canvas_pixels)) if sr_canvas_pixels > 0 else 0.0,
            "raw_bins_640x360": _estimate_bin_count(raw.raw_proposal_area, RAW_BIN_AREA_640_360),
            "raw_bins_256x256": _estimate_bin_count(raw.raw_proposal_area, RAW_BIN_AREA_256_256),
            "dedup_bins_640x360": _estimate_bin_count(candidate_area, RAW_BIN_AREA_640_360),
            "dedup_bins_256x256": _estimate_bin_count(candidate_area, RAW_BIN_AREA_256_256),
            **plan.stats,
        }

        return PreparedGOP(
            gop_index=raw.gop_index,
            frame_ids=raw.frame_ids,
            active_frame_ids=raw.active_frame_ids,
            submitted_at=raw.submitted_at,
            ready_at=time.time(),
            frames=raw.frames,
            frame_refs=raw.frame_refs,
            proposals=raw.proposals,
            clusters={frame_id: [] for frame_id in raw.frame_ids},
            candidates=plan.candidates,
            bins=plan.bins,
            placements=plan.placements,
            deferred=plan.deferred_candidates,
            cpu_stats={
                "decode_seconds": raw.decode_seconds,
                "proposal_seconds": raw.proposal_seconds,
                "proposal_bgsub_seconds": raw.proposal_bgsub_seconds,
                "proposal_morphology_seconds": raw.proposal_morphology_seconds,
                "proposal_contour_seconds": raw.proposal_contour_seconds,
                "proposal_consolidate_seconds": raw.proposal_consolidate_seconds,
                "proposal_split_seconds": raw.proposal_split_seconds,
                "proposal_materialize_seconds": raw.proposal_materialize_seconds,
                "proposal_sync_overhead_seconds": raw.proposal_sync_overhead_seconds,
                "proposal_collect_seconds": raw.collect_seconds,
                "match_seconds": match_time,
                "ranking_seconds": ranking_time,
                "packing_seconds": packing_time,
                "finalize_seconds": finalize_seconds,
                "cpu_stage_seconds": cpu_stage_total,
                "worker_hidden_seconds": max(0.0, cpu_stage_total - cpu_total),
                "candidate_sort_seconds": float(plan.stats.get("candidate_sort_seconds", 0.0)),
                "admission_seconds": float(plan.stats.get("admission_seconds", 0.0)),
                "compact_pack_seconds": float(plan.stats.get("compact_pack_seconds", 0.0)),
                "render_bin_seconds": float(plan.stats.get("render_bin_seconds", 0.0)),
                "repack_count": int(plan.stats.get("repack_count", 0)),
                "free_rect_count": int(plan.stats.get("free_rect_count", 0)),
                "cpu_total_seconds": cpu_total,
            },
            area_stats=area_stats,
            worker_stats=raw.worker_stats,
        )

    def _finalize_raw_proposal_sr_gop(self, raw: RawGOPInput) -> PreparedGOP:
        """Finalize a GOP where each selected raw proposal owns one SR bin."""

        if raw.gop_index not in self.raw_budget_by_gop:
            raise KeyError(
                f"Missing raw_proposal_sr budget for GOP {raw.gop_index}. "
                "Run Full RACE first and pass its runtime_stats.json via --raw_budget_stats."
            )
        target_count = int(self.raw_budget_by_gop[raw.gop_index])
        clusters_by_frame = {
            frame_id: self._single_view_clusters(frame_id, raw.proposals.get(frame_id, {}))
            for frame_id in raw.frame_ids
        }
        candidates, ranking_time = build_ranked_candidates(
            raw.frame_ids,
            clusters_by_frame,
            raw.frames,
            debug_gop_index=None,
        )

        plan = build_raw_proposal_plan(
            candidates,
            target_count=target_count,
            sr_batch_size=self.raw_proposal_sr_batch_size,
        )
        packing_time = float(plan.stats.get("packing_seconds", 0.0))
        finalize_seconds = ranking_time + packing_time
        cpu_stage_total = raw.decode_seconds + raw.proposal_seconds + finalize_seconds
        cpu_total = raw.collect_seconds + finalize_seconds
        area_stats = build_raw_proposal_area_stats(
            raw_proposal_count=raw.raw_proposal_count,
            raw_proposal_area=raw.raw_proposal_area,
            plan=plan,
            target_count=target_count,
        )

        return PreparedGOP(
            gop_index=raw.gop_index,
            frame_ids=raw.frame_ids,
            active_frame_ids=raw.active_frame_ids,
            submitted_at=raw.submitted_at,
            ready_at=time.time(),
            frames=raw.frames,
            frame_refs=raw.frame_refs,
            proposals=raw.proposals,
            clusters=clusters_by_frame,
            candidates=plan.candidates,
            bins=plan.bins,
            placements=plan.placements,
            deferred=plan.deferred_candidates,
            cpu_stats={
                "decode_seconds": raw.decode_seconds,
                "proposal_seconds": raw.proposal_seconds,
                "proposal_bgsub_seconds": raw.proposal_bgsub_seconds,
                "proposal_morphology_seconds": raw.proposal_morphology_seconds,
                "proposal_contour_seconds": raw.proposal_contour_seconds,
                "proposal_consolidate_seconds": raw.proposal_consolidate_seconds,
                "proposal_split_seconds": raw.proposal_split_seconds,
                "proposal_materialize_seconds": raw.proposal_materialize_seconds,
                "proposal_sync_overhead_seconds": raw.proposal_sync_overhead_seconds,
                "proposal_collect_seconds": raw.collect_seconds,
                "match_seconds": 0.0,
                "ranking_seconds": ranking_time,
                "packing_seconds": packing_time,
                "finalize_seconds": finalize_seconds,
                "cpu_stage_seconds": cpu_stage_total,
                "worker_hidden_seconds": max(0.0, cpu_stage_total - cpu_total),
                "candidate_sort_seconds": float(plan.stats.get("candidate_sort_seconds", 0.0)),
                "admission_seconds": float(plan.stats.get("admission_seconds", 0.0)),
                "compact_pack_seconds": float(plan.stats.get("compact_pack_seconds", 0.0)),
                "render_bin_seconds": float(plan.stats.get("render_bin_seconds", 0.0)),
                "repack_count": int(plan.stats.get("repack_count", 0)),
                "free_rect_count": int(plan.stats.get("free_rect_count", 0)),
                "raw_budget_count": int(plan.stats.get("raw_budget_count", target_count)),
                "raw_selected_count": int(plan.stats.get("raw_selected_count", len(plan.selected_candidates))),
                "raw_padding_bin_count": int(plan.stats.get("raw_padding_bin_count", 0)),
                "raw_sr_batch_size": int(plan.stats.get("raw_sr_batch_size", self.raw_proposal_sr_batch_size)),
                "cpu_total_seconds": cpu_total,
            },
            area_stats=area_stats,
            worker_stats=raw.worker_stats,
        )

    def _open_captures(self) -> dict[str, cv2.VideoCapture]:
        caps = {}
        for cam in self.cameras:
            path = os.path.join(self.video_dir, f"{cam}_aligned.avi")
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video for {cam}: {path}")
            caps[cam] = cap
        return caps

    def seek(self, start_frame: int) -> None:
        if self._caps is None:
            return
        for cap in self._caps.values():
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, start_frame - 1))

    def close(self) -> None:
        if self._proposal_pool is not None:
            self._proposal_pool.close()
        if self._caps is not None:
            for cap in self._caps.values():
                cap.release()

    def _decode_gop(
        self,
        start_frame: int,
        max_frame: int | None = None,
    ) -> tuple[list[int], dict[int, dict[str, np.ndarray]]]:
        frame_ids = []
        frames_by_frame: dict[int, dict[str, np.ndarray]] = {}
        for offset in range(self.gop):
            frame_id = start_frame + offset
            if max_frame is not None and frame_id > max_frame:
                break
            frames = {}
            for cam, cap in self._caps.items():
                ret, frame = cap.read()
                if ret:
                    frames[cam] = frame
            if not frames:
                break
            frame_ids.append(frame_id)
            frames_by_frame[frame_id] = frames
        return frame_ids, frames_by_frame

    def _submit_worker_gop(
        self,
        start_frame: int,
        max_frame: int | None,
        gop_index: int,
    ) -> WorkerGOPJob:
        if self._proposal_pool is None:
            raise RuntimeError("Worker GOP submission requires ProposalWorkerPool")
        job_id = f"g{gop_index:06d}_f{start_frame:06d}"
        submitted_at = time.time()
        self._proposal_pool.submit(job_id, start_frame=start_frame, max_frame=max_frame)
        return WorkerGOPJob(
            job_id=job_id,
            gop_index=int(gop_index),
            start_frame=int(start_frame),
            max_frame=max_frame,
            submitted_at=submitted_at,
        )

    def _collect_worker_gop(self, job: WorkerGOPJob) -> RawGOPInput | None:
        """Turn worker payloads into shared-memory frame views and proposals."""

        if self._proposal_pool is None:
            raise RuntimeError("Worker GOP collection requires ProposalWorkerPool")
        worker_results = self._proposal_pool.collect(job.job_id)
        _ = time.time() - job.submitted_at

        frame_ids = sorted(
            {
                int(frame_id)
                for payload in worker_results.values()
                for frame_id in payload.get("frame_ids", [])
            }
        )
        if not frame_ids:
            return None
        active_frame_ids = sorted(
            {
                int(frame_id)
                for payload in worker_results.values()
                for frame_id in payload.get("recorded_frame_ids", [])
            }
        )

        frames_by_frame: dict[int, dict[str, np.ndarray]] = {frame_id: {} for frame_id in frame_ids}
        frame_refs_by_frame: dict[int, dict[str, dict[str, int]]] = {frame_id: {} for frame_id in frame_ids}
        proposals: dict[int, dict[str, list[Proposal]]] = {}
        worker_stats_by_camera: dict[str, dict[str, float]] = {}
        raw_proposal_count = 0
        raw_proposal_area = 0
        decode_time = 0.0
        proposal_bgsub_time = 0.0
        proposal_morphology_time = 0.0
        proposal_contour_time = 0.0
        proposal_consolidate_time = 0.0
        proposal_split_time = 0.0
        proposal_materialize_time = 0.0

        for cam_id in self.cameras:
            payload = worker_results.get(cam_id)
            if payload is None:
                continue
            stats = payload.get("stats", {})
            worker_stats_by_camera[cam_id] = {
                "worker_total_seconds": float(stats.get("worker_total_seconds", 0.0)),
                "worker_total_with_put_seconds": float(stats.get("worker_total_with_put_seconds", 0.0)),
                "decode_seconds": float(stats.get("decode_seconds", 0.0)),
                "shm_write_seconds": float(stats.get("shm_write_seconds", 0.0)),
                "proposal_process_seconds": float(stats.get("proposal_process_seconds", 0.0)),
                "num_proposals": int(stats.get("num_proposals", 0)),
                "queue_put_seconds": float(stats.get("queue_put_seconds", 0.0)),
                "queue_get_seconds": float(stats.get("queue_get_seconds", 0.0)),
                "queue_put_stats_get_seconds": float(stats.get("queue_put_stats_get_seconds", 0.0)),
                "collect_total_seconds": float(stats.get("collect_total_seconds", 0.0)),
                "frame_bytes": float(stats.get("frame_bytes", 0.0)),
                "bgsub_seconds": float(stats.get("bgsub_seconds", 0.0)),
                "gray_seconds": float(stats.get("gray_seconds", 0.0)),
                "mog2_seconds": float(stats.get("mog2_seconds", 0.0)),
                "morphology_seconds": float(stats.get("morphology_seconds", 0.0)),
                "contour_seconds": float(stats.get("contour_seconds", 0.0)),
                "consolidate_seconds": float(stats.get("consolidate_seconds", 0.0)),
                "split_seconds": float(stats.get("split_seconds", 0.0)),
                "materialize_seconds": float(stats.get("materialize_seconds", 0.0)),
            }
            decode_time = max(decode_time, float(stats.get("decode_seconds", 0.0)))
            proposal_bgsub_time += float(stats.get("bgsub_seconds", 0.0))
            proposal_morphology_time += float(stats.get("morphology_seconds", 0.0))
            proposal_contour_time += float(stats.get("contour_seconds", 0.0))
            proposal_consolidate_time += float(stats.get("consolidate_seconds", 0.0))
            proposal_split_time += float(stats.get("split_seconds", 0.0))
            proposal_materialize_time += float(stats.get("materialize_seconds", 0.0))

            for frame_id, frame_ref in payload.get("frame_refs_by_frame", {}).items():
                frame_id = int(frame_id)
                frames_by_frame.setdefault(frame_id, {})[cam_id] = self._proposal_pool.frame_view(
                    cam_id,
                    int(frame_ref["slot"]),
                    int(frame_ref["offset"]),
                )
                frame_refs_by_frame.setdefault(frame_id, {})[cam_id] = {
                    "slot": int(frame_ref["slot"]),
                    "offset": int(frame_ref["offset"]),
                }
            for frame_id, cam_props in payload.get("proposals_by_frame", {}).items():
                frame_id = int(frame_id)
                proposals.setdefault(frame_id, {})[cam_id] = cam_props
                raw_proposal_count += len(cam_props)
                raw_proposal_area += sum(_bbox_area(proposal.bbox) for proposal in cam_props)
                if self.proposal_generator is not None:
                    self.proposal_generator.generated.extend(cam_props)

        worker_max_total = max(
            (stats.get("worker_total_seconds", 0.0) for stats in worker_stats_by_camera.values()),
            default=0.0,
        )
        proposal_time = max(0.0, worker_max_total - decode_time)
        proposal_sync_overhead = 0.0
        collect_seconds = max(
            (stats.get("collect_total_seconds", 0.0) for stats in worker_stats_by_camera.values()),
            default=0.0,
        )
        for frame_id in frame_ids:
            proposals.setdefault(frame_id, {})
            frames_by_frame.setdefault(frame_id, {})

        return RawGOPInput(
            gop_index=job.gop_index,
            frame_ids=frame_ids,
            active_frame_ids=active_frame_ids,
            submitted_at=job.submitted_at,
            frames=frames_by_frame,
            frame_refs=frame_refs_by_frame,
            proposals=proposals,
            raw_proposal_count=raw_proposal_count,
            raw_proposal_area=raw_proposal_area,
            decode_seconds=decode_time,
            proposal_seconds=proposal_time,
            proposal_bgsub_seconds=proposal_bgsub_time,
            proposal_morphology_seconds=proposal_morphology_time,
            proposal_contour_seconds=proposal_contour_time,
            proposal_consolidate_seconds=proposal_consolidate_time,
            proposal_split_seconds=proposal_split_time,
            proposal_materialize_seconds=proposal_materialize_time,
            worker_stats=worker_stats_by_camera,
            collect_seconds=collect_seconds,
            proposal_sync_overhead_seconds=proposal_sync_overhead,
        )

    def _finalize_raw_gop(self, raw: RawGOPInput, cpu_started: float) -> PreparedGOP:
        """Run main-thread CPU work after proposal collection.

        This stage performs cross-camera matching, ranks the best view from each
        cluster, applies the SR-bin budget, and computes bin placements. The
        actual image crops are still deferred to GPU materialization.
        """

        if self.baseline_mode == "regenhance_static":
            return self._finalize_regenhance_static_raw_gop(raw)
        if self.baseline_mode == "raw_proposal_sr":
            return self._finalize_raw_proposal_sr_gop(raw)

        clusters_by_frame: dict[int, list[Cluster]] = {}
        match_time = 0.0

        for frame_id in raw.frame_ids:
            frame_props = raw.proposals.get(frame_id, {})
            if self.cross_camera_dedup:
                t0 = time.time()
                clusters = self.matcher.match_frame(frame_id, frame_props)
                match_time += time.time() - t0
            else:
                clusters = self._single_view_clusters(frame_id, frame_props)
            clusters_by_frame[frame_id] = clusters

        candidates, ranking_time = build_ranked_candidates(
            raw.frame_ids,
            clusters_by_frame,
            raw.frames,
            debug_gop_index=raw.gop_index if raw.gop_index == 31 else None,
        )

        t0 = time.time()
        if self.baseline_mode == "raw_proposal_sr":
            selected_candidates, bins, placements, deferred, budget_deferred, packing_profile = build_one_candidate_per_bin_plan(
                candidates,
                self.max_sr_bins,
                apply_budget=False,
            )
        elif self.baseline_mode == "race_no_compact_packing":
            selected_candidates, bins, placements, deferred, budget_deferred, packing_profile = build_one_candidate_per_bin_plan(
                candidates,
                self.max_sr_bins,
                apply_budget=True,
            )
        else:
            selected_candidates, bins, placements, deferred, budget_deferred, packing_profile = build_compact_packing_plan(
                candidates,
                self.max_sr_bins,
            )
        packing_time = time.time() - t0
        _ = cpu_started
        finalize_seconds = match_time + ranking_time + packing_time
        cpu_stage_total = (
            raw.decode_seconds
            + raw.proposal_seconds
            + finalize_seconds
        )
        cpu_total = raw.collect_seconds + finalize_seconds

        area_stats = build_race_area_stats(
            baseline_mode=self.baseline_mode,
            cross_camera_dedup=self.cross_camera_dedup,
            raw_proposal_count=raw.raw_proposal_count,
            raw_proposal_area=raw.raw_proposal_area,
            candidates=candidates,
            selected_candidates=selected_candidates,
            budget_deferred=budget_deferred,
            deferred=deferred,
            bins=bins,
            placements=placements,
            max_sr_bins=self.max_sr_bins,
            bin_width=int(race_core.BIN_W),
            bin_height=int(race_core.BIN_H),
        )

        return PreparedGOP(
            gop_index=raw.gop_index,
            frame_ids=raw.frame_ids,
            active_frame_ids=raw.active_frame_ids,
            submitted_at=raw.submitted_at,
            ready_at=time.time(),
            frames=raw.frames,
            frame_refs=raw.frame_refs,
            proposals=raw.proposals,
            clusters=clusters_by_frame,
            candidates=candidates,
            bins=bins,
            placements=placements,
            deferred=deferred,
            cpu_stats={
                "decode_seconds": raw.decode_seconds,
                "proposal_seconds": raw.proposal_seconds,
                "proposal_bgsub_seconds": raw.proposal_bgsub_seconds,
                "proposal_morphology_seconds": raw.proposal_morphology_seconds,
                "proposal_contour_seconds": raw.proposal_contour_seconds,
                "proposal_consolidate_seconds": raw.proposal_consolidate_seconds,
                "proposal_split_seconds": raw.proposal_split_seconds,
                "proposal_materialize_seconds": raw.proposal_materialize_seconds,
                "proposal_sync_overhead_seconds": raw.proposal_sync_overhead_seconds,
                "proposal_collect_seconds": raw.collect_seconds,
                "match_seconds": match_time,
                "ranking_seconds": ranking_time,
                "packing_seconds": packing_time,
                "finalize_seconds": finalize_seconds,
                "cpu_stage_seconds": cpu_stage_total,
                "worker_hidden_seconds": max(0.0, cpu_stage_total - cpu_total),
                "candidate_sort_seconds": float(packing_profile.get("candidate_sort_seconds", 0.0)),
                "admission_seconds": float(packing_profile.get("admission_seconds", 0.0)),
                "compact_pack_seconds": float(packing_profile.get("compact_pack_seconds", 0.0)),
                "render_bin_seconds": float(packing_profile.get("render_bin_seconds", 0.0)),
                "repack_count": int(packing_profile.get("repack_count", 0)),
                "free_rect_count": int(packing_profile.get("free_rect_count", 0)),
                "cpu_total_seconds": cpu_total,
            },
            area_stats=area_stats,
            worker_stats=raw.worker_stats,
        )

    def _prepare_sync_raw_gop(
        self,
        start_frame: int,
        max_frame: int | None,
        submitted_at: float,
    ) -> RawGOPInput | None:
        """Decode/propose a GOP in-process and return the common raw GOP shape."""

        decode_started = time.time()
        frame_ids, frames_by_frame = self._decode_gop(start_frame, max_frame=max_frame)
        decode_time = time.time() - decode_started
        if not frame_ids:
            return None

        proposal_time = 0.0
        proposal_bgsub_time = 0.0
        proposal_morphology_time = 0.0
        proposal_contour_time = 0.0
        proposal_consolidate_time = 0.0
        proposal_split_time = 0.0
        proposal_materialize_time = 0.0
        proposals: dict[int, dict[str, list[Proposal]]] = {}
        frame_refs_by_frame: dict[int, dict[str, dict[str, int]]] = {frame_id: {} for frame_id in frame_ids}
        raw_proposal_count = 0
        raw_proposal_area = 0
        active_frame_ids: list[int] = []

        for frame_id in frame_ids:
            t0 = time.time()
            frame_props, frame_stats = self.proposal_generator.process_frame(frame_id, frames_by_frame[frame_id])
            proposal_time += time.time() - t0
            if bool(frame_stats.get("record", False)):
                active_frame_ids.append(frame_id)
            proposal_bgsub_time += float(frame_stats.get("bgsub_seconds", 0.0))
            proposal_morphology_time += float(frame_stats.get("morphology_seconds", 0.0))
            proposal_contour_time += float(frame_stats.get("contour_seconds", 0.0))
            proposal_consolidate_time += float(frame_stats.get("consolidate_seconds", 0.0))
            proposal_split_time += float(frame_stats.get("split_seconds", 0.0))
            proposal_materialize_time += float(frame_stats.get("materialize_seconds", 0.0))
            proposals[frame_id] = frame_props
            for cam_props in frame_props.values():
                raw_proposal_count += len(cam_props)
                raw_proposal_area += sum(_bbox_area(proposal.bbox) for proposal in cam_props)

        worker_stats_by_camera = {
            cam_id: {
                "worker_total_seconds": 0.0,
                "worker_total_with_put_seconds": 0.0,
                "decode_seconds": 0.0,
                "shm_write_seconds": 0.0,
                "proposal_process_seconds": 0.0,
                "queue_put_seconds": 0.0,
                "queue_get_seconds": 0.0,
                "queue_put_stats_get_seconds": 0.0,
                "collect_total_seconds": 0.0,
                "frame_bytes": 0.0,
                "bgsub_seconds": 0.0,
                "gray_seconds": 0.0,
                "mog2_seconds": 0.0,
                "morphology_seconds": 0.0,
                "contour_seconds": 0.0,
                "consolidate_seconds": 0.0,
                "split_seconds": 0.0,
                "materialize_seconds": 0.0,
            }
            for cam_id in self.cameras
        }

        for frame_id in frame_ids:
            proposals.setdefault(frame_id, {})
            frames_by_frame.setdefault(frame_id, {})

        return RawGOPInput(
            gop_index=self._gop_counter,
            frame_ids=frame_ids,
            active_frame_ids=active_frame_ids,
            submitted_at=submitted_at,
            frames=frames_by_frame,
            frame_refs=frame_refs_by_frame,
            proposals=proposals,
            raw_proposal_count=raw_proposal_count,
            raw_proposal_area=raw_proposal_area,
            decode_seconds=decode_time,
            proposal_seconds=proposal_time,
            proposal_bgsub_seconds=proposal_bgsub_time,
            proposal_morphology_seconds=proposal_morphology_time,
            proposal_contour_seconds=proposal_contour_time,
            proposal_consolidate_seconds=proposal_consolidate_time,
            proposal_split_seconds=proposal_split_time,
            proposal_materialize_seconds=proposal_materialize_time,
            worker_stats=worker_stats_by_camera,
            collect_seconds=decode_time + proposal_time,
            proposal_sync_overhead_seconds=0.0,
        )

    def prepare_gop(self, start_frame: int, max_frame: int | None = None) -> PreparedGOP | None:
        cpu_started = time.time()

        if self._proposal_pool is not None:
            job = self._submit_worker_gop(start_frame, max_frame, self._gop_counter)
            raw = self._collect_worker_gop(job)
        else:
            raw = self._prepare_sync_raw_gop(start_frame, max_frame, cpu_started)

        if raw is None:
            return None
        return self._finalize_raw_gop(raw, cpu_started)

    def _save_sr_bins(
        self,
        prepared: PreparedGOP,
        sr_bins: list[np.ndarray | torch.Tensor],
        *,
        sr_inputs: list[np.ndarray | torch.Tensor] | None = None,
    ) -> None:
        if not self.save_outputs:
            return
        for idx, current_bin in enumerate(prepared.bins):
            base = os.path.join(self.output_dir, "sr_bins", f"g{prepared.gop_index:04d}_bin{idx:02d}")
            input_image = current_bin.image
            if sr_inputs is not None and idx < len(sr_inputs):
                input_image = tensor_to_bgr_image(sr_inputs[idx]) if torch.is_tensor(sr_inputs[idx]) else sr_inputs[idx]
            cv2.imwrite(base + "_input.jpg", input_image)
            if idx < len(sr_bins):
                sr_image = tensor_to_bgr_image(sr_bins[idx]) if torch.is_tensor(sr_bins[idx]) else sr_bins[idx]
                cv2.imwrite(base + "_sr.jpg", sr_image)

    def _save_frame_result(
        self,
        frame_id: int,
        cam_id: str,
        frame_hr: np.ndarray | torch.Tensor,
        boxes: np.ndarray,
        scores: np.ndarray,
        labels: np.ndarray,
    ) -> None:
        if not self.save_outputs:
            return
        if torch.is_tensor(frame_hr):
            vis = tensor_to_bgr_image(frame_hr)
        else:
            vis = frame_hr.copy()
        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                vis,
                f"{int(label)}:{float(score):.2f}",
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
        out_path = os.path.join(self.output_dir, "visualizations", f"frame{frame_id:06d}_{cam_id}.jpg")
        cv2.imwrite(out_path, vis)

    def process_gop(self, prepared: PreparedGOP) -> dict[str, Any]:
        """Execute the serialized main GPU path for one prepared GOP.

        Data flow: shared-memory frame views -> CUDA frame batch -> GPU SR bins
        -> SR engine -> blend all HR frames -> detector chunks -> detections.
        """

        gpu_started = time.time()
        with nvtx_range(f"gop:{prepared.gop_index:04d}:stage:gpu_total"):
            detect_targets = build_detect_targets(prepared, cameras=self.cameras)
            detect_frame_batch, transfer_timing = copy_detect_frames(
                prepared,
                detect_targets,
                device=self.sr_device,
                proposal_pool=self._proposal_pool,
            )

            sr_bins, sr_launch_plan, sr_timing = run_sr_stage(
                prepared,
                detect_targets,
                detect_frame_batch,
                baseline_mode=self.baseline_mode,
                device=self.sr_device,
                sr_model=self.sr_model,
                sr_launch_policy=self.sr_launch_policy,
                sr_batch_latency_ms=self.sr_batch_latency_ms,
                save_sr_bins=self._save_sr_bins,
            )

            det_started = time.time()
            det_chunk_size = get_detect_chunk_size(
                self.detector_runner,
                detector_batch_size=self.detector_batch_size,
            )
            frame_hrs_all, detect_blend_seconds = blend_detect_frames(
                prepared,
                detect_targets,
                detect_frame_batch,
                sr_bins,
                baseline_mode=self.baseline_mode,
                device=self.sr_device,
            )
            detect_timing = run_detect_stage(
                prepared,
                detect_targets,
                frame_hrs_all,
                detector_runner=self.detector_runner,
                chunk_size=det_chunk_size,
                baseline_mode=self.baseline_mode,
                latency_fps=self.latency_fps,
                save_frame_result=self._save_frame_result,
                detection_records=self.detection_records,
                frame_latency_records=self.frame_latency_records,
            )
            detect_timing["detect_blend_seconds"] = detect_blend_seconds
            detect_timing["detect_seconds"] = time.time() - det_started
        gpu_total = time.time() - gpu_started

        result = build_runtime_stats_record(
            prepared,
            bin_width=int(race_core.BIN_W),
            bin_height=int(race_core.BIN_H),
            sr_launch_plan=sr_launch_plan,
            sr_launch_policy=self.sr_launch_policy,
            sr_timing=sr_timing,
            transfer_timing=transfer_timing,
            detect_timing=detect_timing,
            gpu_total_seconds=gpu_total,
        )
        self.runtime_stats.append(result)
        return result

    @staticmethod
    def format_gop_summary(summary: dict[str, Any]) -> str:
        return _format_gop_summary(summary)

    def run(self, *, start_frame: int = 1, num_frames: int | None = None) -> list[dict[str, Any]]:
        """Run GOPs until `num_frames` is exhausted.

        In worker mode, proposal generation for GOP k+1 overlaps with CPU/GPU
        processing of GOP k. Finalize and GPU work are still serialized in the
        main process, which is why visible GOP time is reported as CPU + GPU.
        """

        self.seek(start_frame)
        limit = None if num_frames is None else start_frame + num_frames - 1
        summaries: list[dict[str, Any]] = []

        if self._proposal_pool is not None:
            next_start = start_frame
            current_job = self._submit_worker_gop(
                next_start,
                limit,
                self._gop_counter,
            )
            while current_job is not None:
                raw = self._collect_worker_gop(current_job)
                if raw is None:
                    break

                next_start = raw.frame_ids[-1] + 1
                if limit is not None and next_start > limit:
                    next_job = None
                else:
                    next_job = self._submit_worker_gop(
                        next_start,
                        limit,
                        raw.gop_index + 1,
                    )

                prepared = self._finalize_raw_gop(raw, current_job.submitted_at)
                self._gop_counter = raw.gop_index + 1
                summary = self.process_gop(prepared)
                summaries.append(summary)
                print(self.format_gop_summary(summary), flush=True)
                current_job = next_job

            self._write_runtime_outputs()
            return summaries

        next_start = start_frame

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self.prepare_gop, next_start, limit)
            while future is not None:
                prepared = future.result()
                if prepared is None:
                    break

                self._gop_counter += 1
                next_start = prepared.frame_ids[-1] + 1
                if limit is not None and next_start > limit:
                    next_future = None
                else:
                    next_future = executor.submit(self.prepare_gop, next_start, limit)

                summary = self.process_gop(prepared)
                summaries.append(summary)
                print(self.format_gop_summary(summary), flush=True)
                future = next_future

        self._write_runtime_outputs()
        return summaries

    def _write_runtime_outputs(self) -> None:
        write_runtime_outputs(
            output_dir=self.output_dir,
            runtime_stats=self.runtime_stats,
            detection_records=self.detection_records,
            frame_latency_records=self.frame_latency_records,
            proposal_cache_path=self.proposal_cache_path,
            generated_proposals=(
                self.proposal_generator.generated
                if self.proposal_generator is not None
                else None
            ),
            cameras=self.cameras,
            warmup_frames=(
                self.proposal_generator.cfg["warmup_frames"]
                if self.proposal_generator is not None
                else None
            ),
        )


def homography_loader_cameras(loader: HomographyArtifactLoader) -> list[str]:
    if loader.cameras:
        return list(loader.cameras)
    cameras = set()
    for pair in loader.iter_pairs():
        cameras.add(pair.src_cam)
        cameras.add(pair.ref_cam)
    return sorted(cameras)
