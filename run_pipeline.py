from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import cv2
import pycuda.driver as cuda

if __package__ is None or __package__ == "":
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from RACE.artifacts import HomographyArtifactLoader
from RACE.runtime import GOPOrchestrator, OnlineProposalGenerator, ProposalMatcher
from RACE.detect_infer import Yolo11TRTDetector
from RACE.core import set_bin_size
from RACE.config import (
    BIN_AREA_256_256,
    BIN_AREA_640_360,
    THROUGHPUT_TAIL_FRAMES,
    format_run_config,
    normalize_run_args,
    parse_args,
)
from RACE.sr_infer import SRBatchInfer
from RACE.runtime.output import run_detection_eval_if_requested, write_run_summary
from RACE.runtime.timing import summarize_tail_frame_latency, summarize_tail_throughput


class MultiBatchSRRunner:
    """Load one static SR TensorRT engine per exact batch size."""

    def __init__(self, engine_map: dict[int, str], cfx: cuda.Context):
        self.cfx = cfx
        self.engine_map = {int(batch_size): str(path) for batch_size, path in engine_map.items()}
        self.runners: dict[int, SRBatchInfer] = {}

        for batch_size in sorted(self.engine_map):
            engine_path = Path(self.engine_map[batch_size])
            if not engine_path.exists():
                raise FileNotFoundError(
                    f"Missing SR engine for batch size {batch_size}: {engine_path}"
                )

            class SRArgs:
                sr_model_path = str(engine_path)

            self.runners[batch_size] = SRBatchInfer(SRArgs(), cfx)

    def inference(self, imgs):
        """Dispatch the SR batch to the engine whose batch size matches K."""

        batch_size = int(imgs.shape[0])
        runner = self.runners.get(batch_size)
        if runner is None:
            raise RuntimeError(
                f"No SR engine loaded for batch size {batch_size}. "
                f"Available batch sizes: {sorted(self.runners)}"
            )
        return runner.inference(imgs)

    def close(self) -> None:
        for runner in self.runners.values():
            runner.close()
        self.runners.clear()


def parse_camera_ids(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    cameras = [item.strip() for item in raw.split(",") if item.strip()]
    return cameras or None


def apply_cpu_thread_limit(count: int | None) -> None:
    if count is None or count <= 0:
        return
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[name] = str(count)
    cv2.setNumThreads(int(count))
    try:
        import torch

        torch.set_num_threads(int(count))
        torch.set_num_interop_threads(max(1, int(count)))
    except Exception:
        pass


def infer_engine_map(sr_model_path: str, batch_sizes: tuple[int, ...]) -> dict[int, str]:
    """Infer sibling SR engine paths such as EDSR_256_b3.engine from one path."""

    path = Path(sr_model_path).resolve()
    match = re.match(r"^(?P<prefix>.+)_b(?P<batch>\d+)(?P<suffix>\.engine)$", path.name)
    if match:
        prefix = match.group("prefix")
        suffix = match.group("suffix")
        return {
            batch_size: str(path.parent / f"{prefix}_b{batch_size}{suffix}")
            for batch_size in batch_sizes
        }

    base_dir = Path(sr_model_path).resolve().parent
    return {
        batch_size: str(base_dir / f"EDSR_256_b{batch_size}.engine")
        for batch_size in batch_sizes
    }


def load_batch_latency_ms(latency_json_path: str) -> dict[int, float]:
    """Load measured SR latency by batch size for profile-based planning."""

    payload = json.loads(Path(latency_json_path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "batch_latency_ms" in payload:
        return {
            int(batch_size): float(latency)
            for batch_size, latency in payload["batch_latency_ms"].items()
        }

    rows = payload
    if isinstance(payload, dict) and "rows" in payload:
        rows = payload["rows"]
    if not isinstance(rows, list):
        raise ValueError(
            f"Unsupported SR latency JSON format in {latency_json_path}. "
            "Expected a benchmark row list or a dict with batch_latency_ms."
        )

    latency_by_batch: dict[int, float] = {}
    for row in rows:
        if "batch_size" not in row or "mean_ms" not in row:
            continue
        latency_by_batch[int(row["batch_size"])] = float(row["mean_ms"])
    if not latency_by_batch:
        raise ValueError(f"No batch latency rows found in {latency_json_path}")
    return latency_by_batch


def resolve_camera_ids(homography_loader: HomographyArtifactLoader, requested: tuple[str, ...] | None) -> tuple[str, ...]:
    """Resolve and validate the camera subset used by this run."""

    available = tuple(
        homography_loader.cameras
        or sorted({cam for pair in homography_loader.iter_pairs() for cam in (pair.src_cam, pair.ref_cam)})
    )
    if not available:
        raise ValueError("No cameras found in homography artifact")
    if requested is None:
        return available

    available_set = set(available)
    unknown = [camera_id for camera_id in requested if camera_id not in available_set]
    if unknown:
        raise ValueError(
            f"Unknown cameras requested: {unknown}. "
            f"Available cameras: {list(available)}"
        )
    return requested


def main() -> None:
    """CLI entry point that wires artifacts, TRT engines, and the GOP runtime."""

    args = normalize_run_args(parse_args())
    apply_cpu_thread_limit(args.cpu_threads)
    os.makedirs(args.output_dir, exist_ok=True)
    set_bin_size(args.bin_width, args.bin_height)

    homography_loader = HomographyArtifactLoader.from_file(args.homography_artifact)
    camera_ids = resolve_camera_ids(homography_loader, args.cameras)
    args.cameras = camera_ids
    print(format_run_config(args), flush=True)

    matcher = ProposalMatcher(homography_loader)
    proposal_generator = OnlineProposalGenerator(
        camera_ids,
        cfg={"proposal_worker_threads": args.proposal_threads_per_camera},
    )

    cuda.init()
    try:
        cuda.Context.pop()
    except Exception:
        pass
    cfx = cuda.Device(0).make_context()
    sr_engine_map = infer_engine_map(args.sr_model, args.sr_batch_sizes)
    sr_batch_latency_ms = None
    if args.sr_launch_policy == "profile":
        raw_sr_batch_latency_ms = load_batch_latency_ms(args.sr_latency_json)
        sr_batch_latency_ms = {
            batch_size: latency
            for batch_size, latency in raw_sr_batch_latency_ms.items()
            if batch_size in sr_engine_map
        }
        missing_latency = [batch_size for batch_size in args.sr_batch_sizes if batch_size not in sr_batch_latency_ms]
        if missing_latency:
            raise ValueError(
                f"Missing SR latency for batch sizes {missing_latency} in {args.sr_latency_json}"
            )

    sr_model = MultiBatchSRRunner(sr_engine_map, cfx)
    detector = Yolo11TRTDetector(
        args.det_model,
        cfx,
        conf_thresh=args.conf_thresh,
        class_ids=args.class_ids,
    )

    orchestrator = GOPOrchestrator(
        video_dir=args.video_dir,
        matcher=matcher,
        sr_model=sr_model,
        detector=detector,
        output_dir=args.output_dir,
        proposal_generator=proposal_generator,
        proposal_cache_path=None,
        gop=args.gop,
        max_sr_bins=args.max_sr_bins if args.max_sr_bins > 0 else None,
        sr_batch_latency_ms=sr_batch_latency_ms,
        sr_launch_policy=args.sr_launch_policy,
        save_outputs=not args.disable_save_outputs,
        detection_device="cuda",
        sr_device="cuda",
        cross_camera_dedup=args.baseline in {"race", "race_no_compact_packing"},
        baseline_mode=args.baseline,
        regenhance_mb_size=args.regenhance_mb_size,
        regenhance_sr_batch_size=args.regenhance_sr_batch_size,
        detector_batch_size=(
            args.regenhance_sr_batch_size
            if args.baseline == "regenhance_static" else None
        ),
        latency_fps=args.latency_fps,
    )

    try:
        summaries = orchestrator.run()

        total_raw_area = sum(int(summary.get("raw_proposal_area", 0)) for summary in summaries)
        total_dedup_area = sum(int(summary.get("dedup_candidate_area", 0)) for summary in summaries)
        total_placed_area = sum(int(summary.get("placed_candidate_area", 0)) for summary in summaries)
        total_raw_count = sum(int(summary.get("raw_proposal_count", 0)) for summary in summaries)
        total_dedup_count = sum(int(summary.get("dedup_candidate_count", 0)) for summary in summaries)
        total_placed_count = sum(int(summary.get("placed_candidate_count", 0)) for summary in summaries)
        total_raw_bins_640_360_per_gop = sum(int(summary.get("raw_bins_640x360", 0)) for summary in summaries)
        total_raw_bins_256_256_per_gop = sum(int(summary.get("raw_bins_256x256", 0)) for summary in summaries)
        total_dedup_bins_640_360_per_gop = sum(int(summary.get("dedup_bins_640x360", 0)) for summary in summaries)
        total_dedup_bins_256_256_per_gop = sum(int(summary.get("dedup_bins_256x256", 0)) for summary in summaries)
        total_reduced_bins_640_360_per_gop = total_raw_bins_640_360_per_gop - total_dedup_bins_640_360_per_gop
        total_reduced_bins_256_256_per_gop = total_raw_bins_256_256_per_gop - total_dedup_bins_256_256_per_gop
        opened_bin_counts = [int(summary.get("opened_bin_count", 0)) for summary in summaries]
        total_opened_bin_count = sum(opened_bin_counts)
        total_sr_canvas_pixels = sum(int(summary.get("sr_canvas_pixels", 0)) for summary in summaries)
        total_placed_pixels = sum(int(summary.get("placed_pixels", 0)) for summary in summaries)
        fill_ratio = (
            float(total_placed_pixels) / float(total_sr_canvas_pixels)
            if total_sr_canvas_pixels > 0 else 0.0
        )
        avg_opened_bin_count = (
            float(total_opened_bin_count) / float(len(opened_bin_counts))
            if opened_bin_counts else 0.0
        )
        cross_camera_dedup = all(bool(summary.get("cross_camera_dedup", True)) for summary in summaries)

        raw_bins_640_360 = int((total_raw_area + BIN_AREA_640_360 - 1) // BIN_AREA_640_360) if total_raw_area > 0 else 0
        raw_bins_256_256 = int((total_raw_area + BIN_AREA_256_256 - 1) // BIN_AREA_256_256) if total_raw_area > 0 else 0
        dedup_bins_640_360 = int((total_dedup_area + BIN_AREA_640_360 - 1) // BIN_AREA_640_360) if total_dedup_area > 0 else 0
        dedup_bins_256_256 = int((total_dedup_area + BIN_AREA_256_256 - 1) // BIN_AREA_256_256) if total_dedup_area > 0 else 0
        reduced_bins_640_360 = raw_bins_640_360 - dedup_bins_640_360
        reduced_bins_256_256 = raw_bins_256_256 - dedup_bins_256_256
        reduction_ratio = 0.0
        if total_raw_area > 0:
            reduction_ratio = 1.0 - (float(total_dedup_area) / float(total_raw_area))

        print(
            "[RACE Summary] "
            f"cross_camera_dedup={'on' if cross_camera_dedup else 'off'} "
            f"raw_proposals={total_raw_count} "
            f"raw_area={total_raw_area} "
            f"dedup_proposals={total_dedup_count} "
            f"dedup_area={total_dedup_area} "
            f"placed_proposals={total_placed_count} "
            f"placed_area={total_placed_area} "
            f"area_reduction={reduction_ratio:.2%}"
        )
        print(
            "[RACE Summary] "
            f"raw_bins_640x360={raw_bins_640_360} "
            f"raw_bins_256x256={raw_bins_256_256} "
            f"dedup_bins_640x360={dedup_bins_640_360} "
            f"dedup_bins_256x256={dedup_bins_256_256} "
            f"reduced_bins_640x360={reduced_bins_640_360} "
            f"reduced_bins_256x256={reduced_bins_256_256}"
        )
        print(
            "[RACE Summary Per-GOP Sum] "
            f"raw_bins_640x360={total_raw_bins_640_360_per_gop} "
            f"raw_bins_256x256={total_raw_bins_256_256_per_gop} "
            f"dedup_bins_640x360={total_dedup_bins_640_360_per_gop} "
            f"dedup_bins_256x256={total_dedup_bins_256_256_per_gop} "
            f"reduced_bins_640x360={total_reduced_bins_640_360_per_gop} "
            f"reduced_bins_256x256={total_reduced_bins_256_256_per_gop}"
        )
        print(
            "[RACE Summary Opened Bins] "
            f"total={total_opened_bin_count} "
            f"avg_per_gop={avg_opened_bin_count:.2f} "
            f"counts={opened_bin_counts}"
        )
        print(
            "[RACE Summary Packing Efficiency] "
            f"sr_canvas_pixels={total_sr_canvas_pixels} "
            f"placed_pixels={total_placed_pixels} "
            f"fill_ratio={fill_ratio:.2%}"
        )
        throughput = summarize_tail_throughput(summaries, tail_frames=THROUGHPUT_TAIL_FRAMES)
        print(
            "[RACE Summary Throughput Tail] "
            f"tail_frames={THROUGHPUT_TAIL_FRAMES} "
            f"cutoff_frame={int(throughput.get('cutoff_frame_id', 0))} "
            f"gops={int(throughput['gops'])} "
            f"per_camera_frames={int(throughput['per_camera_frames'])} "
            f"total_camera_frames={int(throughput['total_camera_frames'])} "
            f"detect_input_frames={int(throughput['detect_input_frames'])} "
            f"streams={int(throughput['streams'])} "
            f"cpu={float(throughput['cpu_seconds']) * 1000.0:.3f}ms "
            f"gpu={float(throughput['gpu_seconds']) * 1000.0:.3f}ms"
        )
        print(
            "[RACE Summary Throughput Tail] "
            f"overlap_time={float(throughput['overlap_seconds']) * 1000.0:.3f}ms "
            f"camera_fps={float(throughput['camera_fps_overlap']):.2f}"
        )
        print(
            "[RACE Summary Transfer Tail] "
            "mode=direct "
            f"frame_copy={float(throughput['transfer_frame_copy_seconds']) * 1000.0:.3f}ms "
            f"compare_time={float(throughput['transfer_compare_seconds']) * 1000.0:.3f}ms"
        )
        print(
            "[RACE Summary Throughput Tail Sequential] "
            f"sequential_time={float(throughput['sequential_seconds']) * 1000.0:.3f}ms "
            f"camera_fps={float(throughput['camera_fps_sequential']):.2f}"
        )
        latency = summarize_tail_frame_latency(
            orchestrator.frame_latency_records,
            tail_frames=THROUGHPUT_TAIL_FRAMES,
        )
        print(
            "[RACE Summary Main-Path Latency Tail] "
            f"tail_frames={THROUGHPUT_TAIL_FRAMES} "
            f"cutoff_frame={int(latency['cutoff_frame_id'])} "
            f"per_camera_frames={int(latency['per_camera_frames'])} "
            f"total_camera_frames={int(latency['total_camera_frames'])} "
            f"main_path_p50={float(latency['frame_p50_ms']):.3f}ms "
            f"main_path_p95={float(latency['frame_p95_ms']):.3f}ms "
            f"main_path_p99={float(latency['frame_p99_ms']):.3f}ms"
        )
        print(
            "[RACE Summary Latency Breakdown Tail] "
            f"cpu_postprocess_p95={float(latency['cpu_postprocess_p95_ms']):.3f}ms "
            f"ready_p50={float(latency['ready_p50_ms']):.3f}ms "
            f"ready_p95={float(latency['ready_p95_ms']):.3f}ms "
            f"ready_p99={float(latency['ready_p99_ms']):.3f}ms "
            f"gop_wait_p95={float(latency['gop_wait_p95_ms']):.3f}ms "
            f"logical_gop_p95={float(latency['logical_gop_p95_ms']):.3f}ms "
            f"wall_p95={float(latency['wall_p95_ms']):.3f}ms"
        )
        eval_csv_path = run_detection_eval_if_requested(args)
        write_run_summary(args, eval_csv_path)
    finally:
        try:
           cuda.Context.synchronize()
        except Exception:
            pass
        try:
            detector.close()
        except Exception as exc:
            print(f"[WARN] detector.close() failed: {exc}", flush=True)
        try:
            sr_model.close()
        except Exception as exc:
            print(f"[WARN] sr_model.close() failed: {exc}", flush=True)
        orchestrator.close()
        cfx.pop() 


if __name__ == "__main__":
    main()
    
