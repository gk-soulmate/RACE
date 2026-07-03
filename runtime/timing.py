from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch


@contextmanager
def nvtx_range(name: str):
    """Push an NVTX range when CUDA is available; otherwise act as a no-op."""

    if torch.cuda.is_available():
        torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()
    else:
        yield


def fmt_ms(seconds: float | int | None) -> str:
    """Format seconds as a compact millisecond string for GOP summaries."""

    return f"{float(seconds or 0.0) * 1000.0:.1f}ms"


def infer_stream_count(summary: dict[str, Any]) -> int:
    """Infer how many camera streams contributed to a GOP summary."""

    worker_stats = summary.get("worker_stats_by_camera", {}) or {}
    if isinstance(worker_stats, dict) and worker_stats:
        return max(1, len(worker_stats))

    active_frame_ids = summary.get("active_frame_ids") or summary.get("frame_ids") or []
    detect_input_count = int(summary.get("detect_input_count", 0) or 0)
    if active_frame_ids and detect_input_count > 0:
        return max(1, int(round(detect_input_count / float(len(active_frame_ids)))))
    return 1


def format_gop_summary(summary: dict[str, Any]) -> str:
    """Format the compact per-GOP runtime summary printed during execution."""

    worker_stats = summary.get("worker_stats_by_camera", {}) or {}
    if worker_stats:
        bottleneck_cam = max(
            worker_stats,
            key=lambda cam: worker_stats[cam].get("worker_total_seconds", 0.0),
        )
        bottleneck_stats = worker_stats[bottleneck_cam]
        worker_slow_ms = bottleneck_stats.get("worker_total_seconds", 0.0) * 1000.0
        worker_decode_ms = bottleneck_stats.get("decode_seconds", 0.0) * 1000.0
        worker_shm_write_ms = bottleneck_stats.get("shm_write_seconds", 0.0) * 1000.0
        worker_proposal_ms = bottleneck_stats.get("proposal_process_seconds", 0.0) * 1000.0
        worker_queue_put_ms = bottleneck_stats.get("queue_put_seconds", 0.0) * 1000.0
    else:
        bottleneck_cam = "single_process"
        worker_slow_ms = summary.get("decode_seconds", 0.0) * 1000.0 + summary.get("proposal_seconds", 0.0) * 1000.0
        worker_decode_ms = summary.get("decode_seconds", 0.0) * 1000.0
        worker_shm_write_ms = 0.0
        worker_proposal_ms = summary.get("proposal_seconds", 0.0) * 1000.0
        worker_queue_put_ms = 0.0

    proposal_collect_ms = summary.get("proposal_collect_seconds", 0.0) * 1000.0
    cpu_postprocess_ms = summary.get(
        "finalize_seconds",
        summary.get("match_seconds", 0.0)
        + summary.get("ranking_seconds", 0.0)
        + summary.get("packing_seconds", 0.0),
    ) * 1000.0
    frame_h2d_ms = summary.get("detect_frame_h2d_seconds", 0.0) * 1000.0
    frame_chw_ms = summary.get("detect_frame_gpu_convert_seconds", 0.0) * 1000.0
    frame_gpu_copy_ms = frame_h2d_ms + frame_chw_ms
    visible_cpu_ms = summary["cpu_total_seconds"] * 1000.0
    visible_gpu_ms = (
        frame_gpu_copy_ms
        + summary.get("sr_seconds", 0.0) * 1000.0
        + summary.get("detect_blend_seconds", 0.0) * 1000.0
        + summary.get("detect_seconds", 0.0) * 1000.0
    )
    total_ms = visible_cpu_ms + visible_gpu_ms
    per_camera_frame_count = len(summary.get("frame_ids", []))
    stream_count = infer_stream_count(summary)
    total_camera_frame_count = per_camera_frame_count * stream_count
    camera_fps = total_camera_frame_count * 1000.0 / total_ms if total_ms > 0.0 else 0.0
    worker_overlapped_ms = max(0.0, worker_slow_ms - proposal_collect_ms)
    worker_other_ms = max(
        0.0,
        worker_slow_ms - worker_decode_ms - worker_shm_write_ms - worker_proposal_ms,
    )

    compact_lines = [
        (
            f"[GOP {summary['gop_index']:04d}] "
            "============================================"
        ),
        (
            f"per_camera_frames={per_camera_frame_count} "
            f"total_camera_frames={total_camera_frame_count} "
            f"mode={summary.get('baseline_mode', 'race')} "
            f"props={summary.get('raw_proposal_count', 0)} "
            f"cand={summary.get('num_candidates', 0)} "
            f"placed={summary.get('num_placements', 0)} "
            f"bins={summary.get('opened_bin_count', 0)} "
            f"bin_size={summary.get('bin_width', 0)}x{summary.get('bin_height', 0)} "
            f"plan={summary.get('sr_launch_plan', [])} "
            f"sr_policy={summary.get('sr_launch_policy', 'profile')}"
        ),
        (
            f"packing_efficiency: sr_canvas_pixels={summary.get('sr_canvas_pixels', 0)} "
            f"placed_pixels={summary.get('placed_pixels', 0)} "
            f"fill_ratio={float(summary.get('fill_ratio', 0.0)):.2%}"
        ),
        (
            f"visible: cpu={visible_cpu_ms:.1f}ms "
            f"gpu={visible_gpu_ms:.1f}ms "
            f"total={total_ms:.1f}ms "
            f"camera_fps={camera_fps:.1f}"
        ),
        (
            f"cpu: proposal_collect={proposal_collect_ms:.1f}ms "
            f"cpu_postprocess={cpu_postprocess_ms:.1f}ms "
            f"(match={summary.get('match_seconds', 0.0) * 1000.0:.1f}ms "
            f"rank={summary.get('ranking_seconds', 0.0) * 1000.0:.1f}ms "
            f"pack={summary.get('packing_seconds', 0.0) * 1000.0:.1f}ms)"
        ),
        (
            f"worker: overlapped={worker_overlapped_ms:.1f}ms "
            f"worker_slow={worker_slow_ms:.1f}ms "
            f"decode={worker_decode_ms:.1f}ms "
            f"shm_write={worker_shm_write_ms:.1f}ms "
            f"proposal={worker_proposal_ms:.1f}ms "
            f"other={worker_other_ms:.1f}ms "
            f"queue_put={worker_queue_put_ms:.1f}ms "
            f"bottleneck={bottleneck_cam}"
        ),
        (
            f"gpu: frame_copy={frame_gpu_copy_ms:.1f}ms "
            f"(h2d={frame_h2d_ms:.1f}ms "
            f"chw={frame_chw_ms:.1f}ms) "
            f"sr_total={fmt_ms(summary.get('sr_seconds', 0.0))} "
            f"(bin_materialize={fmt_ms(summary.get('sr_materialize_seconds', 0.0))} "
            f"pre_process={fmt_ms(summary.get('sr_copy_seconds', 0.0))} "
            f"infer={fmt_ms(summary.get('sr_inference_seconds', 0.0))})"
        ),
        (
            f"blend_frames={fmt_ms(summary.get('detect_blend_seconds', 0.0))}"
        ),
        (
            f"gpu_detect: total={fmt_ms(summary.get('detect_seconds', 0.0))} "
            f"plan={summary.get('detect_batch_plan', [])} "
            f"opt_batch={summary.get('detect_engine_opt_batch', 1)} "
            f"max_batch={summary.get('detect_engine_max_batch', 1)}"
        ),
        (
            f"to_tensor={fmt_ms(summary.get('detect_to_tensor_seconds', 0.0))} "
            f"pre={fmt_ms(summary.get('detect_preprocess_seconds', 0.0))} "
            f"trt={fmt_ms(summary.get('detect_trt_seconds', 0.0))} "
            f"parse={fmt_ms(summary.get('detect_parse_seconds', 0.0))} "
            f"save={fmt_ms(summary.get('detect_save_seconds', 0.0))}"
        ),
        (
            f"gpu_detect_trt: setup={fmt_ms(summary.get('detect_trt_setup_seconds', 0.0))} "
            f"enqueue={fmt_ms(summary.get('detect_trt_enqueue_seconds', 0.0))} "
            f"sync={fmt_ms(summary.get('detect_trt_sync_seconds', 0.0))}"
        ),
    ]
    return "\n".join(compact_lines)


def summarize_tail_throughput(
    summaries: list[dict],
    *,
    tail_frames: int = 1500,
) -> dict[str, float | int]:
    """Aggregate the last `tail_frames` into throughput counters."""

    if not summaries:
        return {
            "gops": 0,
            "per_camera_frames": 0,
            "total_camera_frames": 0,
            "detect_input_frames": 0,
            "streams": 0,
            "cpu_seconds": 0.0,
            "gpu_seconds": 0.0,
            "overlap_seconds": 0.0,
            "sequential_seconds": 0.0,
            "transfer_frame_copy_seconds": 0.0,
            "transfer_compare_seconds": 0.0,
            "camera_fps_overlap": 0.0,
            "camera_fps_sequential": 0.0,
        }

    max_frame_id = max(int(frame_id) for summary in summaries for frame_id in summary.get("frame_ids", []))
    cutoff_frame_id = max_frame_id - int(tail_frames) + 1
    selected = [
        summary for summary in summaries
        if summary.get("frame_ids") and max(int(frame_id) for frame_id in summary["frame_ids"]) >= cutoff_frame_id
    ]

    per_camera_frame_count = sum(len(summary.get("frame_ids", [])) for summary in selected)
    total_camera_frame_count = sum(
        len(summary.get("frame_ids", [])) * infer_stream_count(summary)
        for summary in selected
    )
    detect_input_frame_count = sum(int(summary.get("detect_input_count", 0)) for summary in selected)
    stream_count = (
        int(round(total_camera_frame_count / float(per_camera_frame_count)))
        if per_camera_frame_count > 0 else 0
    )
    cpu_seconds = 0.0
    gpu_seconds = 0.0
    transfer_frame_copy_seconds = 0.0
    for summary in selected:
        frame_gpu_copy_seconds = (
            float(summary.get("detect_frame_h2d_seconds", 0.0))
            + float(summary.get("detect_frame_gpu_convert_seconds", 0.0))
        )
        transfer_frame_copy_seconds += frame_gpu_copy_seconds
        cpu_seconds += float(summary.get("cpu_total_seconds", 0.0))
        gpu_seconds += (
            frame_gpu_copy_seconds
            + float(summary.get("sr_seconds", 0.0))
            + float(summary.get("detect_blend_seconds", 0.0))
            + float(summary.get("detect_seconds", 0.0))
        )
    # Current worker mode overlaps next-GOP proposal with this main-thread path,
    # but finalize and GPU work are still serialized for each GOP.
    overlap_seconds = cpu_seconds + gpu_seconds
    sequential_seconds = cpu_seconds + gpu_seconds
    transfer_compare_seconds = transfer_frame_copy_seconds
    camera_fps_overlap = (
        float(total_camera_frame_count) / overlap_seconds if overlap_seconds > 0 else 0.0
    )
    camera_fps_sequential = (
        float(total_camera_frame_count) / sequential_seconds if sequential_seconds > 0 else 0.0
    )

    return {
        "gops": len(selected),
        "per_camera_frames": per_camera_frame_count,
        "total_camera_frames": total_camera_frame_count,
        "detect_input_frames": detect_input_frame_count,
        "streams": stream_count,
        "cutoff_frame_id": cutoff_frame_id,
        "cpu_seconds": cpu_seconds,
        "gpu_seconds": gpu_seconds,
        "overlap_seconds": overlap_seconds,
        "sequential_seconds": sequential_seconds,
        "transfer_frame_copy_seconds": transfer_frame_copy_seconds,
        "transfer_compare_seconds": transfer_compare_seconds,
        "camera_fps_overlap": camera_fps_overlap,
        "camera_fps_sequential": camera_fps_sequential,
    }


def percentile(values: list[float], q: float) -> float:
    """Return a linear-interpolated percentile for a list of values."""

    if not values:
        return 0.0
    sorted_values = sorted(float(value) for value in values)
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * float(q)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    frac = rank - low
    return sorted_values[low] * (1.0 - frac) + sorted_values[high] * frac


def summarize_tail_frame_latency(
    records: list[dict],
    *,
    tail_frames: int = 1500,
) -> dict[str, float | int]:
    """Summarize per-camera-frame latency on the serialized main path."""

    if not records:
        return {
            "per_camera_frames": 0,
            "total_camera_frames": 0,
            "cutoff_frame_id": 0,
            "frame_p50_ms": 0.0,
            "frame_p95_ms": 0.0,
            "frame_p99_ms": 0.0,
            "ready_p50_ms": 0.0,
            "ready_p95_ms": 0.0,
            "ready_p99_ms": 0.0,
            "cpu_postprocess_p95_ms": 0.0,
            "wall_p95_ms": 0.0,
            "gop_wait_p95_ms": 0.0,
            "logical_gop_p95_ms": 0.0,
        }

    max_frame_id = max(int(record["frame_id"]) for record in records)
    cutoff_frame_id = max_frame_id - int(tail_frames) + 1
    selected = [
        record for record in records
        if int(record["frame_id"]) >= cutoff_frame_id
    ]
    per_camera_frame_count = len({int(record["frame_id"]) for record in selected})
    total_camera_frame_count = len(selected)
    frame_values = [
        float(record.get("main_path_latency_ms", record.get("frame_latency_ms", 0.0)))
        for record in selected
    ]
    ready_values = [float(record.get("ready_latency_ms", 0.0)) for record in selected]
    cpu_values = [float(record.get("cpu_postprocess_ms", 0.0)) for record in selected]
    wall_values = [float(record.get("wall_latency_ms", 0.0)) for record in selected]
    wait_values = [float(record.get("gop_tail_wait_ms", 0.0)) for record in selected]
    logical_values = [
        float(record.get("logical_gop_latency_ms", 0.0))
        if "logical_gop_latency_ms" in record
        else float(record.get("gop_tail_wait_ms", 0.0)) + float(record.get("main_path_latency_ms", record.get("frame_latency_ms", 0.0)))
        for record in selected
    ]
    return {
        "per_camera_frames": per_camera_frame_count,
        "total_camera_frames": total_camera_frame_count,
        "cutoff_frame_id": cutoff_frame_id,
        "frame_p50_ms": percentile(frame_values, 0.50),
        "frame_p95_ms": percentile(frame_values, 0.95),
        "frame_p99_ms": percentile(frame_values, 0.99),
        "ready_p50_ms": percentile(ready_values, 0.50),
        "ready_p95_ms": percentile(ready_values, 0.95),
        "ready_p99_ms": percentile(ready_values, 0.99),
        "cpu_postprocess_p95_ms": percentile(cpu_values, 0.95),
        "wall_p95_ms": percentile(wall_values, 0.95),
        "gop_wait_p95_ms": percentile(wait_values, 0.95),
        "logical_gop_p95_ms": percentile(logical_values, 0.95),
    }
