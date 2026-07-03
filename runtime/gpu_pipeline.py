from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
import time
from typing import Any, TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

import RACE.core as race_core
from RACE.core import PlacementEntry, blend_back_frames_torch, optimize_launch_plan, run_sr_batch
from RACE.planning.regenhance_static import blend_back_frames_torch_rotated
from RACE.runtime.timing import nvtx_range
from RACE.runtime.workers import ProposalWorkerPool

if TYPE_CHECKING:
    from RACE.runtime.schemas import PreparedGOP

DetectTarget = tuple[int, str, np.ndarray, dict[str, int] | None]
SaveSRBinsFn = Callable[..., None]
SaveFrameResultFn = Callable[[int, str, np.ndarray | torch.Tensor, np.ndarray, np.ndarray, np.ndarray], None]


def copy_detect_targets_to_gpu(
    detect_targets: list[DetectTarget],
    *,
    device: str | torch.device,
    proposal_pool: ProposalWorkerPool | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Copy LR detect frames from shared memory views to one CUDA NCHW batch."""

    device = torch.device(device)
    timing = {
        "cpu_stage_seconds": 0.0,
        "h2d_seconds": 0.0,
        "gpu_convert_seconds": 0.0,
    }
    if not detect_targets:
        return torch.empty((0, 3, 0, 0), device=device, dtype=torch.float32), timing

    first = detect_targets[0][2]
    if first.ndim != 3 or first.shape[-1] != 3:
        raise ValueError(f"Expected HWC BGR frames, got shape={first.shape}")
    count = len(detect_targets)

    cpu_started = time.time()
    host_batches: list[np.ndarray] = []
    run_start = 0
    while run_start < count:
        run_cam = detect_targets[run_start][1]
        run_end = run_start + 1
        while run_end < count and detect_targets[run_end][1] == run_cam:
            run_end += 1
        host_batch: np.ndarray | None = None
        if proposal_pool is not None:
            ref0 = detect_targets[run_start][3]
            if ref0 is not None:
                slot = int(ref0["slot"])
                offset0 = int(ref0["offset"])
                contiguous = True
                for idx in range(run_start, run_end):
                    _, cam_id, frame_lr, frame_ref = detect_targets[idx]
                    if frame_lr.shape != first.shape:
                        raise ValueError(f"Expected same frame shape in GOP, got {frame_lr.shape} and {first.shape}")
                    if (
                        frame_ref is None
                        or cam_id != run_cam
                        or int(frame_ref["slot"]) != slot
                        or int(frame_ref["offset"]) != offset0 + (idx - run_start)
                    ):
                        contiguous = False
                        break
                if contiguous:
                    host_batch = proposal_pool.frame_block(
                        run_cam,
                        slot,
                        offset0,
                        offset0 + (run_end - run_start),
                    )
        if host_batch is None:
            host_batch = np.stack(
                [np.ascontiguousarray(frame_lr) for _, _, frame_lr, _ in detect_targets[run_start:run_end]],
                axis=0,
            )
        host_batches.append(np.ascontiguousarray(host_batch))
        run_start = run_end
    timing["cpu_stage_seconds"] = time.time() - cpu_started

    h2d_started = time.time()
    gpu_batches = [torch.from_numpy(host_batch).to(device=device) for host_batch in host_batches]
    batch_u8 = gpu_batches[0] if len(gpu_batches) == 1 else torch.cat(gpu_batches, dim=0)
    timing["h2d_seconds"] = time.time() - h2d_started

    convert_started = time.time()
    frame_batch = batch_u8.permute(0, 3, 1, 2).float().contiguous()
    timing["gpu_convert_seconds"] = time.time() - convert_started
    return frame_batch, timing


def materialize_bins_on_gpu(
    detect_targets: list[DetectTarget],
    detect_frame_batch: torch.Tensor,
    placements: list[PlacementEntry],
    *,
    device: str | torch.device,
    bin_count: int | None = None,
    return_timing: bool = False,
) -> list[torch.Tensor] | tuple[list[torch.Tensor], dict[str, float]]:
    """Build SR input bins by cropping candidate boxes from full GPU frames."""

    timing = {
        "bin_init_seconds": 0.0,
        "patch_resize_seconds": 0.0,
        "patch_paste_seconds": 0.0,
    }
    if not placements and not bin_count:
        empty: list[torch.Tensor] = []
        return (empty, timing) if return_timing else empty

    started = time.time()
    device = torch.device(device)
    total_bins = int(bin_count or 0)
    if placements:
        total_bins = max(total_bins, max(entry.bin_idx for entry in placements) + 1)
    bins = [
        torch.zeros((3, int(race_core.BIN_H), int(race_core.BIN_W)), device=device, dtype=torch.float32)
        for _ in range(total_bins)
    ]
    target_to_idx = {
        (frame_id, cam_id): idx
        for idx, (frame_id, cam_id, _, _) in enumerate(detect_targets)
    }
    timing["bin_init_seconds"] = time.time() - started

    for entry in placements:
        source_idx = target_to_idx.get((entry.frame_id, entry.cam_id))
        if source_idx is None or entry.bin_idx >= len(bins):
            continue
        frame_tensor = detect_frame_batch[source_idx]
        x, y, w, h = entry.orig_bbox
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(int(frame_tensor.shape[2]), int(x + w))
        y2 = min(int(frame_tensor.shape[1]), int(y + h))
        if x2 <= x1 or y2 <= y1:
            continue
        patch = frame_tensor[:, y1:y2, x1:x2]
        if patch.numel() == 0:
            continue
        if patch.shape[1] != entry.bh or patch.shape[2] != entry.bw:
            resize_started = time.time()
            patch = F.interpolate(
                patch.unsqueeze(0),
                size=(int(entry.bh), int(entry.bw)),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            timing["patch_resize_seconds"] += time.time() - resize_started
        paste_started = time.time()
        bins[entry.bin_idx][:, entry.by:entry.by + entry.bh, entry.bx:entry.bx + entry.bw] = patch
        timing["patch_paste_seconds"] += time.time() - paste_started

    if return_timing:
        return bins, timing
    return bins


def materialize_regenhance_bins_on_gpu(
    detect_targets: list[DetectTarget],
    detect_frame_batch: torch.Tensor,
    placements: list[PlacementEntry],
    *,
    device: str | torch.device,
    bin_count: int | None = None,
    return_timing: bool = False,
) -> list[torch.Tensor] | tuple[list[torch.Tensor], dict[str, float]]:
    """Build RegenHance SR bins and rotate packed regions when requested."""

    timing = {
        "bin_init_seconds": 0.0,
        "patch_resize_seconds": 0.0,
        "patch_paste_seconds": 0.0,
    }
    if not placements and not bin_count:
        empty: list[torch.Tensor] = []
        return (empty, timing) if return_timing else empty

    started = time.time()
    device = torch.device(device)
    total_bins = int(bin_count or 0)
    if placements:
        total_bins = max(total_bins, max(entry.bin_idx for entry in placements) + 1)
    bins = [
        torch.zeros((3, int(race_core.BIN_H), int(race_core.BIN_W)), device=device, dtype=torch.float32)
        for _ in range(total_bins)
    ]
    target_to_idx = {
        (frame_id, cam_id): idx
        for idx, (frame_id, cam_id, _, _) in enumerate(detect_targets)
    }
    timing["bin_init_seconds"] = time.time() - started

    for entry in placements:
        source_idx = target_to_idx.get((entry.frame_id, entry.cam_id))
        if source_idx is None or entry.bin_idx >= len(bins):
            continue
        frame_tensor = detect_frame_batch[source_idx]
        x, y, w, h = entry.orig_bbox
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(int(frame_tensor.shape[2]), int(x + w))
        y2 = min(int(frame_tensor.shape[1]), int(y + h))
        if x2 <= x1 or y2 <= y1:
            continue
        patch = frame_tensor[:, y1:y2, x1:x2]
        if patch.numel() == 0:
            continue
        if entry.metadata.get("rotated", False):
            patch = torch.rot90(patch, k=1, dims=(1, 2)).contiguous()
        if patch.shape[1] != entry.bh or patch.shape[2] != entry.bw:
            resize_started = time.time()
            patch = F.interpolate(
                patch.unsqueeze(0),
                size=(int(entry.bh), int(entry.bw)),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            timing["patch_resize_seconds"] += time.time() - resize_started
        paste_started = time.time()
        bins[entry.bin_idx][:, entry.by:entry.by + entry.bh, entry.bx:entry.bx + entry.bw] = patch
        timing["patch_paste_seconds"] += time.time() - paste_started

    if return_timing:
        return bins, timing
    return bins


class DetectionRunner:
    """Thin batching wrapper around the TensorRT detector."""

    def __init__(self, detector: Any, *, device: str | torch.device | None = None):
        self.detector = detector
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        self.max_batch = max(1, int(getattr(detector, "max_batch", 1) or 1))
        self.opt_batch = max(1, int(getattr(detector, "opt_batch", self.max_batch) or self.max_batch))

    def _to_tensor(self, frame_hr: np.ndarray | torch.Tensor) -> torch.Tensor:
        if torch.is_tensor(frame_hr):
            tensor = frame_hr
            if tensor.ndim == 3 and tensor.shape[0] != 3 and tensor.shape[-1] == 3:
                tensor = tensor.permute(2, 0, 1)
            return tensor.to(self.device).float().contiguous()
        return torch.from_numpy(frame_hr.transpose(2, 0, 1).copy()).to(self.device).float()

    def run(self, frame_hr: np.ndarray | torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tensor = self._to_tensor(frame_hr)
        _, boxes, scores, labels = self.detector.inference_raw(tensor)
        return boxes, scores, labels

    def run_batch(
        self,
        frames_hr: list[np.ndarray | torch.Tensor],
    ) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], list[int], dict[str, float]]:
        """Run detector in chunks that respect the engine max batch size."""

        if not frames_hr:
            return [], [], {}

        convert_started = time.time()
        with nvtx_range(f"detect:to_tensor n={len(frames_hr)}"):
            tensors = [self._to_tensor(frame_hr) for frame_hr in frames_hr]
        convert_seconds = time.time() - convert_started
        supports_batch = hasattr(self.detector, "inference_raw_batch")
        if not supports_batch or self.max_batch <= 1:
            infer_started = time.time()
            results = [self.run(tensor) for tensor in tensors]
            return results, [1] * len(results), {
                "to_tensor_seconds": convert_seconds,
                "preprocess_seconds": 0.0,
                "trt_seconds": time.time() - infer_started,
                "parse_seconds": 0.0,
            }

        chunk_size = max(1, self.max_batch)
        results: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        plan: list[int] = []
        preprocess_seconds = 0.0
        trt_seconds = 0.0
        trt_setup_seconds = 0.0
        trt_enqueue_seconds = 0.0
        trt_sync_seconds = 0.0
        parse_seconds = 0.0
        offset = 0
        while offset < len(tensors):
            current = min(chunk_size, len(tensors) - offset)
            chunk_idx = offset // chunk_size
            with nvtx_range(f"detect:stack chunk={chunk_idx} batch={current}"):
                batch_tensor = torch.stack(tensors[offset:offset + current], dim=0).contiguous()
            with nvtx_range(f"detect:engine chunk={chunk_idx} batch={current}"):
                batch_results = self.detector.inference_raw_batch(batch_tensor)
            detector_timing = getattr(self.detector, "last_timing", {}) or {}
            preprocess_seconds += float(detector_timing.get("preprocess_seconds", 0.0))
            trt_seconds += float(detector_timing.get("trt_seconds", 0.0))
            trt_setup_seconds += float(detector_timing.get("trt_setup_seconds", 0.0))
            trt_enqueue_seconds += float(detector_timing.get("trt_enqueue_seconds", 0.0))
            trt_sync_seconds += float(detector_timing.get("trt_sync_seconds", 0.0))
            parse_seconds += float(detector_timing.get("parse_seconds", 0.0))
            if len(batch_results) != current:
                raise RuntimeError(
                    f"Detector returned {len(batch_results)} results for batch size {current}"
                )
            results.extend(batch_results)
            plan.append(current)
            offset += current
        return results, plan, {
            "to_tensor_seconds": convert_seconds,
            "preprocess_seconds": preprocess_seconds,
            "trt_seconds": trt_seconds,
            "trt_setup_seconds": trt_setup_seconds,
            "trt_enqueue_seconds": trt_enqueue_seconds,
            "trt_sync_seconds": trt_sync_seconds,
            "parse_seconds": parse_seconds,
        }


def build_detect_targets(
    prepared: "PreparedGOP",
    *,
    cameras: Sequence[str],
) -> list[DetectTarget]:
    """Collect full-frame detector inputs for active GOP frames."""

    targets: list[DetectTarget] = []
    for cam_id in cameras:
        for frame_id in prepared.active_frame_ids:
            frame_lr = prepared.frames[frame_id].get(cam_id)
            if frame_lr is None:
                continue
            targets.append(
                (
                    frame_id,
                    cam_id,
                    frame_lr,
                    prepared.frame_refs.get(frame_id, {}).get(cam_id),
                )
            )
    return targets


def copy_detect_frames(
    prepared: "PreparedGOP",
    detect_targets: list[DetectTarget],
    *,
    device: str | torch.device,
    proposal_pool: ProposalWorkerPool | None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Copy GOP detect targets to a CUDA batch and return transfer timing."""

    copy_started = time.time()
    with nvtx_range(f"gop:{prepared.gop_index:04d}:stage:frame_h2d n={len(detect_targets)}"):
        detect_frame_batch, detect_frame_timing = copy_detect_targets_to_gpu(
            detect_targets,
            device=device,
            proposal_pool=proposal_pool,
        )
    transfer_timing = {
        "detect_frame_copy_seconds": time.time() - copy_started,
        "detect_frame_h2d_seconds": float(detect_frame_timing.get("h2d_seconds", 0.0)),
        "detect_frame_gpu_convert_seconds": float(detect_frame_timing.get("gpu_convert_seconds", 0.0)),
        "frame_transfer_mode": "direct",
    }
    return detect_frame_batch, transfer_timing


def build_sr_launch_plan(
    bin_count: int,
    *,
    sr_launch_policy: str,
    sr_batch_latency_ms: dict[int, float],
) -> list[int]:
    """Choose SR launch batches using the configured policy."""

    if sr_launch_policy == "profile":
        return optimize_launch_plan(bin_count, sr_batch_latency_ms)
    if sr_launch_policy == "fixed8":
        if bin_count <= 0:
            return []
        if bin_count % 8 != 0:
            raise ValueError(
                f"fixed8 SR launch requires padded bin_count multiple of 8, got {bin_count}"
            )
        return [8] * (bin_count // 8)
    return [bin_count] if bin_count else []


def run_sr_stage(
    prepared: "PreparedGOP",
    detect_targets: list[DetectTarget],
    detect_frame_batch: torch.Tensor,
    *,
    baseline_mode: str,
    device: str | torch.device,
    sr_model: Any,
    sr_launch_policy: str,
    sr_batch_latency_ms: dict[int, float],
    save_sr_bins: SaveSRBinsFn,
) -> tuple[list[torch.Tensor], list[int], dict[str, Any]]:
    """Materialize SR bins, run SR inference, and save optional SR debug output."""

    sr_materialize_seconds = 0.0
    sr_materialize_bin_init_seconds = 0.0
    sr_materialize_patch_resize_seconds = 0.0
    sr_materialize_patch_paste_seconds = 0.0
    sr_launch_plan = build_sr_launch_plan(
        len(prepared.bins),
        sr_launch_policy=sr_launch_policy,
        sr_batch_latency_ms=sr_batch_latency_ms,
    )
    sr_copy_seconds = 0.0
    sr_inference_seconds = 0.0
    sr_input_bins: list[torch.Tensor] = []
    sr_started = time.time()
    with nvtx_range(f"gop:{prepared.gop_index:04d}:stage:sr_total bins={len(prepared.bins)}"):
        if prepared.active_frame_ids and prepared.bins:
            materialize_started = time.time()
            with nvtx_range(f"gop:{prepared.gop_index:04d}:stage:bin_materialize n={len(prepared.bins)}"):
                if baseline_mode == "regenhance_static":
                    sr_input_bins, sr_materialize_timing = materialize_regenhance_bins_on_gpu(
                        detect_targets,
                        detect_frame_batch,
                        prepared.placements,
                        device=device,
                        bin_count=len(prepared.bins),
                        return_timing=True,
                    )
                else:
                    sr_input_bins, sr_materialize_timing = materialize_bins_on_gpu(
                        detect_targets,
                        detect_frame_batch,
                        prepared.placements,
                        device=device,
                        bin_count=len(prepared.bins),
                        return_timing=True,
                    )
            sr_materialize_seconds = time.time() - materialize_started
            sr_materialize_bin_init_seconds = float(sr_materialize_timing.get("bin_init_seconds", 0.0))
            sr_materialize_patch_resize_seconds = float(sr_materialize_timing.get("patch_resize_seconds", 0.0))
            sr_materialize_patch_paste_seconds = float(sr_materialize_timing.get("patch_paste_seconds", 0.0))
            with nvtx_range(
                f"gop:{prepared.gop_index:04d}:stage:sr_infer bins={len(prepared.bins)} plan={sr_launch_plan}"
            ):
                sr_bins, sr_timing = run_sr_batch(
                    sr_model,
                    sr_input_bins,
                    device=device,
                    launch_plan=sr_launch_plan,
                    return_tensors=True,
                    return_timing=True,
                )
                sr_copy_seconds = float(sr_timing.get("copy_seconds", 0.0))
                sr_inference_seconds = float(sr_timing.get("inference_seconds", 0.0))
        else:
            sr_bins = []
    sr_time = time.time() - sr_started
    with nvtx_range(f"gop:{prepared.gop_index:04d}:stage:save_sr_bins"):
        save_sr_bins(prepared, sr_bins, sr_inputs=sr_input_bins)

    sr_timing = {
        "sr_seconds": sr_time,
        "sr_materialize_seconds": sr_materialize_seconds,
        "sr_materialize_bin_init_seconds": sr_materialize_bin_init_seconds,
        "sr_materialize_patch_resize_seconds": sr_materialize_patch_resize_seconds,
        "sr_materialize_patch_paste_seconds": sr_materialize_patch_paste_seconds,
        "sr_copy_seconds": sr_copy_seconds,
        "sr_inference_seconds": sr_inference_seconds,
    }
    return sr_bins, sr_launch_plan, sr_timing


def blend_detect_frames(
    prepared: "PreparedGOP",
    detect_targets: list[DetectTarget],
    detect_frame_batch: torch.Tensor,
    sr_bins: list[torch.Tensor],
    *,
    baseline_mode: str,
    device: str | torch.device,
) -> tuple[list[Any], float]:
    """Blend all active GOP frames before detector chunking."""

    placements_by_target: dict[tuple[int, str], list[PlacementEntry]] = defaultdict(list)
    for placement in prepared.placements:
        placements_by_target[(placement.frame_id, placement.cam_id)].append(placement)

    if not detect_targets:
        return [], 0.0

    blend_started = time.time()
    with nvtx_range(f"gop:{prepared.gop_index:04d}:stage:blend_all n={len(detect_targets)}"):
        target_placements = [
            placements_by_target.get((frame_id, cam_id), [])
            for frame_id, cam_id, _, _ in detect_targets
        ]
        if baseline_mode == "regenhance_static":
            frame_hrs_all = blend_back_frames_torch_rotated(
                detect_frame_batch,
                sr_bins,
                target_placements,
                device=device,
            )
        else:
            frame_hrs_all = blend_back_frames_torch(
                detect_frame_batch,
                sr_bins,
                target_placements,
                device=device,
            )
    return frame_hrs_all, time.time() - blend_started


def detect_chunk_size(
    detector_runner: DetectionRunner,
    *,
    detector_batch_size: int | None,
) -> int:
    """Validate and return the detector chunk size for this run."""

    chunk_size = max(1, detector_batch_size or detector_runner.max_batch)
    if chunk_size > detector_runner.max_batch:
        raise ValueError(
            f"Detector batch size {chunk_size} exceeds engine max batch "
            f"{detector_runner.max_batch}"
        )
    return chunk_size


def run_detect_stage(
    prepared: "PreparedGOP",
    detect_targets: list[DetectTarget],
    frame_hrs_all: list[Any],
    *,
    detector_runner: DetectionRunner,
    chunk_size: int,
    baseline_mode: str,
    latency_fps: float,
    save_frame_result: SaveFrameResultFn,
    detection_records: list[dict[str, Any]],
    frame_latency_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run detector chunks and append detection/latency records."""

    detect_batch_plan: list[int] = []
    detect_to_tensor_seconds = 0.0
    detect_preprocess_seconds = 0.0
    detect_trt_seconds = 0.0
    detect_trt_setup_seconds = 0.0
    detect_trt_enqueue_seconds = 0.0
    detect_trt_sync_seconds = 0.0
    detect_parse_seconds = 0.0
    detect_save_seconds = 0.0
    # Blend breakdown profiling is intentionally disabled on the hot path
    # because return_timing=True adds CUDA synchronizations.
    # detect_blend_to_tensor_seconds = 0.0
    # detect_blend_upsample_seconds = 0.0
    # detect_blend_patch_resize_seconds = 0.0
    # detect_blend_patch_paste_seconds = 0.0
    with nvtx_range(f"gop:{prepared.gop_index:04d}:stage:detect_total inputs={len(detect_targets)}"):
        for offset in range(0, len(detect_targets), chunk_size):
            chunk_idx = offset // chunk_size
            chunk = detect_targets[offset:offset + chunk_size]
            frame_hrs = frame_hrs_all[offset:offset + len(chunk)]
            with nvtx_range(
                f"gop:{prepared.gop_index:04d}:stage:detect chunk={chunk_idx} n={len(frame_hrs)}"
            ):
                detection_results, chunk_plan, timing = detector_runner.run_batch(frame_hrs)
            detect_batch_plan.extend(chunk_plan)
            detect_to_tensor_seconds += float(timing.get("to_tensor_seconds", 0.0))
            detect_preprocess_seconds += float(timing.get("preprocess_seconds", 0.0))
            detect_trt_seconds += float(timing.get("trt_seconds", 0.0))
            detect_trt_setup_seconds += float(timing.get("trt_setup_seconds", 0.0))
            detect_trt_enqueue_seconds += float(timing.get("trt_enqueue_seconds", 0.0))
            detect_trt_sync_seconds += float(timing.get("trt_sync_seconds", 0.0))
            detect_parse_seconds += float(timing.get("parse_seconds", 0.0))
            save_started = time.time()
            with nvtx_range(
                f"gop:{prepared.gop_index:04d}:stage:record_results chunk={chunk_idx}"
            ):
                for (frame_id, cam_id, _, _), frame_hr, (boxes, scores, labels) in zip(chunk, frame_hrs, detection_results):
                    save_frame_result(frame_id, cam_id, frame_hr, boxes, scores, labels)
                    completion_at = time.time()
                    detection_records.append(
                        {
                            "frame_id": frame_id,
                            "camera_id": cam_id,
                            "boxes": boxes.tolist(),
                            "scores": scores.tolist(),
                            "labels": labels.tolist(),
                        }
                    )
                    frame_interval_ms = (
                        1000.0 / latency_fps
                        if latency_fps > 0.0 else 0.0
                    )
                    gop_tail_frame_id = max(prepared.frame_ids) if prepared.frame_ids else frame_id
                    gop_tail_wait_ms = max(0.0, float(gop_tail_frame_id - frame_id) * frame_interval_ms)
                    ready_latency_ms = max(0.0, (completion_at - prepared.ready_at) * 1000.0)
                    cpu_postprocess_seconds = float(
                        prepared.cpu_stats.get(
                            "finalize_seconds",
                            float(prepared.cpu_stats.get("match_seconds", 0.0))
                            + float(prepared.cpu_stats.get("ranking_seconds", 0.0))
                            + float(prepared.cpu_stats.get("packing_seconds", 0.0)),
                        )
                    )
                    cpu_postprocess_ms = max(0.0, cpu_postprocess_seconds * 1000.0)
                    main_path_latency_ms = cpu_postprocess_ms + ready_latency_ms
                    logical_gop_latency_ms = gop_tail_wait_ms + main_path_latency_ms
                    frame_latency_records.append(
                        {
                            "baseline_mode": baseline_mode,
                            "gop_index": int(prepared.gop_index),
                            "frame_id": int(frame_id),
                            "camera_id": cam_id,
                            "source_fps": float(latency_fps),
                            "gop_tail_frame_id": int(gop_tail_frame_id),
                            "gop_tail_wait_ms": float(gop_tail_wait_ms),
                            "cpu_postprocess_ms": float(cpu_postprocess_ms),
                            "ready_latency_ms": float(ready_latency_ms),
                            "post_ready_latency_ms": float(ready_latency_ms),
                            "main_path_latency_ms": float(main_path_latency_ms),
                            "frame_latency_ms": float(main_path_latency_ms),
                            "logical_gop_latency_ms": float(logical_gop_latency_ms),
                            "wall_latency_ms": float(max(0.0, (completion_at - prepared.submitted_at) * 1000.0)),
                            "detect_chunk_idx": int(chunk_idx),
                            "detect_chunk_size": int(len(chunk)),
                            "num_boxes": int(len(boxes)),
                        }
                    )
            detect_save_seconds += time.time() - save_started

    return {
        "detect_batch_plan": detect_batch_plan,
        "detect_engine_max_batch": detector_runner.max_batch,
        "detect_engine_opt_batch": detector_runner.opt_batch,
        "detect_input_count": len(detect_targets),
        "detect_to_tensor_seconds": detect_to_tensor_seconds,
        "detect_preprocess_seconds": detect_preprocess_seconds,
        "detect_trt_seconds": detect_trt_seconds,
        "detect_trt_setup_seconds": detect_trt_setup_seconds,
        "detect_trt_enqueue_seconds": detect_trt_enqueue_seconds,
        "detect_trt_sync_seconds": detect_trt_sync_seconds,
        "detect_parse_seconds": detect_parse_seconds,
        "detect_save_seconds": detect_save_seconds,
    }
