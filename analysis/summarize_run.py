from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


DEFAULT_TAIL_FRAMES = 1500
DEFAULT_DEADLINE_MS = 100.0


def _to_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_int(value: Any, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * float(q)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] * (1.0 - frac) + ordered[high] * frac


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def load_runtime_stats(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing runtime stats: {path}")
    if path.suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Expected runtime stats list in {path}, got {type(payload).__name__}")
    return payload


def load_frame_latency(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_eval_csv(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "available": False,
            "source": str(path),
            "overall": {},
            "per_camera": {},
        }

    overall: dict[str, Any] = {}
    per_camera: dict[str, dict[str, Any]] = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            scope = str(row.get("scope", "")).strip()
            metrics = {
                "frames": _to_int(row.get("frames")),
                "tp": _to_int(row.get("tp")),
                "fp": _to_int(row.get("fp")),
                "fn": _to_int(row.get("fn")),
                "precision": _to_float(row.get("precision")),
                "recall": _to_float(row.get("recall")),
                "f1": _to_float(row.get("f1")),
            }
            if scope == "overall":
                overall = metrics
            elif scope:
                per_camera[scope] = metrics

    return {
        "available": bool(overall),
        "source": str(path),
        "overall": overall,
        "per_camera": per_camera,
    }


def select_tail_gops(rows: list[dict[str, Any]], tail_frames: int) -> tuple[list[dict[str, Any]], int]:
    if not rows:
        return [], 0
    frame_ids = [
        _to_int(frame_id)
        for row in rows
        for frame_id in (row.get("frame_ids") or [])
    ]
    if not frame_ids or tail_frames <= 0:
        return rows, min(frame_ids) if frame_ids else 0
    cutoff = max(frame_ids) - int(tail_frames) + 1
    selected = [
        row for row in rows
        if row.get("frame_ids") and max(_to_int(frame_id) for frame_id in row["frame_ids"]) >= cutoff
    ]
    return selected, cutoff


def select_tail_frame_records(rows: list[dict[str, Any]], tail_frames: int) -> tuple[list[dict[str, Any]], int]:
    if not rows:
        return [], 0
    frame_ids = [_to_int(row.get("frame_id")) for row in rows]
    if tail_frames <= 0:
        return rows, min(frame_ids)
    cutoff = max(frame_ids) - int(tail_frames) + 1
    return [row for row in rows if _to_int(row.get("frame_id")) >= cutoff], cutoff


def bottleneck_worker_stats(row: dict[str, Any]) -> dict[str, float]:
    worker_stats = row.get("worker_stats_by_camera") or {}
    if isinstance(worker_stats, dict) and worker_stats:
        camera_id, stats = max(
            worker_stats.items(),
            key=lambda item: _to_float(item[1].get("worker_total_with_put_seconds", item[1].get("worker_total_seconds"))),
        )
        total = _to_float(stats.get("worker_total_with_put_seconds", stats.get("worker_total_seconds")))
        decode = _to_float(stats.get("decode_seconds"))
        shm_write = _to_float(stats.get("shm_write_seconds"))
        proposal = _to_float(stats.get("proposal_process_seconds"))
        queue_put = _to_float(stats.get("queue_put_seconds"))
        other = max(0.0, total - decode - shm_write - proposal - queue_put)
        return {
            "camera_id": camera_id,
            "total_seconds": total,
            "decode_seconds": decode,
            "shm_write_seconds": shm_write,
            "proposal_seconds": proposal,
            "queue_put_seconds": queue_put,
            "other_seconds": other,
        }
    decode = _to_float(row.get("decode_seconds"))
    proposal = _to_float(row.get("proposal_seconds"))
    total = decode + proposal
    return {
        "camera_id": "single_process",
        "total_seconds": total,
        "decode_seconds": decode,
        "shm_write_seconds": 0.0,
        "proposal_seconds": proposal,
        "queue_put_seconds": 0.0,
        "other_seconds": 0.0,
    }


def infer_stream_count(row: dict[str, Any]) -> int:
    """Infer the number of camera streams represented by one runtime row."""

    worker_stats = row.get("worker_stats_by_camera") or {}
    if isinstance(worker_stats, dict) and worker_stats:
        return max(1, len(worker_stats))

    active_frame_ids = row.get("active_frame_ids") or row.get("frame_ids") or []
    detect_input_count = _to_int(row.get("detect_input_count"))
    if active_frame_ids and detect_input_count > 0:
        return max(1, int(round(detect_input_count / float(len(active_frame_ids)))))
    return 1


def _avg_ms(rows: list[dict[str, Any]], key: str) -> float:
    return _mean([_to_float(row.get(key)) * 1000.0 for row in rows])


def _avg_ms_sum(rows: list[dict[str, Any]], keys: list[str]) -> float:
    return _mean([
        sum(_to_float(row.get(key)) for key in keys) * 1000.0
        for row in rows
    ])


def _mean_positive_other(total: float, parts: list[float]) -> float:
    return max(0.0, total - sum(parts))


def summarize_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cpu_total = _avg_ms(rows, "finalize_seconds")
    match = _avg_ms(rows, "match_seconds")
    rank = _avg_ms(rows, "ranking_seconds")
    pack = _avg_ms(rows, "packing_seconds")

    frame_copy_total = _avg_ms(rows, "detect_frame_copy_seconds")
    h2d = _avg_ms(rows, "detect_frame_h2d_seconds")
    chw = _avg_ms(rows, "detect_frame_gpu_convert_seconds")

    sr_total = _avg_ms(rows, "sr_seconds")
    sr_materialize = _avg_ms(rows, "sr_materialize_seconds")
    sr_preprocess = _avg_ms(rows, "sr_copy_seconds")
    sr_infer = _avg_ms(rows, "sr_inference_seconds")
    sr_bin_init = _avg_ms(rows, "sr_materialize_bin_init_seconds")
    sr_patch_resize = _avg_ms(rows, "sr_materialize_patch_resize_seconds")
    sr_patch_paste = _avg_ms(rows, "sr_materialize_patch_paste_seconds")

    blend = _avg_ms(rows, "detect_blend_seconds")

    detect_total = _avg_ms(rows, "detect_seconds")
    detect_to_tensor = _avg_ms(rows, "detect_to_tensor_seconds")
    detect_preprocess = _avg_ms(rows, "detect_preprocess_seconds")
    detect_trt = _avg_ms(rows, "detect_trt_seconds")
    detect_parse = _avg_ms(rows, "detect_parse_seconds")
    detect_save = _avg_ms(rows, "detect_save_seconds")
    trt_setup = _avg_ms(rows, "detect_trt_setup_seconds")
    trt_enqueue = _avg_ms(rows, "detect_trt_enqueue_seconds")
    trt_sync = _avg_ms(rows, "detect_trt_sync_seconds")

    total = _avg_ms_sum(rows, [
        "finalize_seconds",
        "detect_frame_copy_seconds",
        "sr_seconds",
        "detect_blend_seconds",
        "detect_seconds",
    ])

    return {
        "total": total,
        "cpu_postprocess": {
            "total": cpu_total,
            "match": match,
            "rank": rank,
            "pack": pack,
            "other": _mean_positive_other(cpu_total, [match, rank, pack]),
        },
        "frame_copy": {
            "total": frame_copy_total,
            "h2d": h2d,
            "chw": chw,
            "other": _mean_positive_other(frame_copy_total, [h2d, chw]),
        },
        "sr_total": {
            "total": sr_total,
            "bin_materialize": sr_materialize,
            "pre_process": sr_preprocess,
            "infer": sr_infer,
            "other": _mean_positive_other(sr_total, [sr_materialize, sr_preprocess, sr_infer]),
            "bin_materialize_detail": {
                "bin_init": sr_bin_init,
                "patch_resize": sr_patch_resize,
                "patch_paste": sr_patch_paste,
                "other": _mean_positive_other(sr_materialize, [sr_bin_init, sr_patch_resize, sr_patch_paste]),
            },
        },
        "blend": {
            "total": blend,
        },
        "detect_total": {
            "total": detect_total,
            "to_tensor": detect_to_tensor,
            "pre": detect_preprocess,
            "trt": detect_trt,
            "parse": detect_parse,
            "save": detect_save,
            "other": _mean_positive_other(
                detect_total,
                [detect_to_tensor, detect_preprocess, detect_trt, detect_parse, detect_save],
            ),
            "trt_detail": {
                "setup": trt_setup,
                "enqueue": trt_enqueue,
                "sync": trt_sync,
                "other": _mean_positive_other(detect_trt, [trt_setup, trt_enqueue, trt_sync]),
            },
        },
    }


def summarize_runtime(rows: list[dict[str, Any]], *, tail_frames: int) -> dict[str, Any]:
    selected, cutoff_frame_id = select_tail_gops(rows, tail_frames)
    first = selected[0] if selected else (rows[0] if rows else {})

    per_camera_frame_count = sum(len(row.get("frame_ids", [])) for row in selected)
    total_camera_frame_count = sum(
        len(row.get("frame_ids", [])) * infer_stream_count(row)
        for row in selected
    )
    detect_input_frame_count = sum(_to_int(row.get("detect_input_count")) for row in selected)

    cpu_seconds = 0.0
    gpu_seconds = 0.0
    main_path_seconds = 0.0
    for row in selected:
        frame_gpu_copy = _to_float(row.get("detect_frame_h2d_seconds")) + _to_float(row.get("detect_frame_gpu_convert_seconds"))
        cpu_seconds += _to_float(row.get("cpu_total_seconds"))
        gpu_seconds += (
            frame_gpu_copy
            + _to_float(row.get("sr_seconds"))
            + _to_float(row.get("detect_blend_seconds"))
            + _to_float(row.get("detect_seconds"))
        )
        main_path_seconds += (
            _to_float(row.get("finalize_seconds"))
            + _to_float(row.get("detect_frame_copy_seconds"))
            + _to_float(row.get("sr_seconds"))
            + _to_float(row.get("detect_blend_seconds"))
            + _to_float(row.get("detect_seconds"))
        )

    pipeline_seconds = cpu_seconds + gpu_seconds
    raw_proposals = sum(_to_int(row.get("raw_proposal_count")) for row in selected)
    worker_rows = [bottleneck_worker_stats(row) for row in selected]

    sr_canvas_pixels = sum(_to_float(row.get("sr_canvas_pixels")) for row in selected)
    placed_pixels = sum(_to_float(row.get("placed_pixels")) for row in selected)
    opened_bins = sum(_to_int(row.get("opened_bin_count")) for row in selected)
    bin_width = _to_int(first.get("bin_width"))
    bin_height = _to_int(first.get("bin_height"))
    streams = int(round(total_camera_frame_count / per_camera_frame_count)) if per_camera_frame_count > 0 else 0
    camera_fps = total_camera_frame_count / pipeline_seconds if pipeline_seconds > 0 else 0.0
    main_path_camera_fps = total_camera_frame_count / main_path_seconds if main_path_seconds > 0 else 0.0
    return {
        "baseline_mode": first.get("baseline_mode", first.get("baseline", "unknown")),
        "gops": len(selected),
        "tail_frames": int(tail_frames),
        "cutoff_frame_id": int(cutoff_frame_id),
        "per_camera_frames": int(per_camera_frame_count),
        "total_camera_frames": int(total_camera_frame_count),
        "detect_input_frames": int(detect_input_frame_count),
        "streams": streams,
        "throughput": {
            "pipeline_seconds": pipeline_seconds,
            "main_path_seconds": main_path_seconds,
            "cpu_seconds": cpu_seconds,
            "gpu_seconds": gpu_seconds,
            "camera_fps": camera_fps,
            "main_path_camera_fps": main_path_camera_fps,
        },
        "breakdown_ms": summarize_breakdown(selected),
        "worker_ms": {
            "bottleneck_total": _mean([row["total_seconds"] * 1000.0 for row in worker_rows]),
            "decode": _mean([row["decode_seconds"] * 1000.0 for row in worker_rows]),
            "shm_write": _mean([row["shm_write_seconds"] * 1000.0 for row in worker_rows]),
            "proposal": _mean([row["proposal_seconds"] * 1000.0 for row in worker_rows]),
            "queue_put": _mean([row["queue_put_seconds"] * 1000.0 for row in worker_rows]),
            "other": _mean([row["other_seconds"] * 1000.0 for row in worker_rows]),
        },
        "sr_workload": {
            "bin_size": {
                "width": bin_width,
                "height": bin_height,
            },
            "bins_sum": opened_bins,
            "sr_canvas_pixels_sum": sr_canvas_pixels,
            "placed_pixels_sum": placed_pixels,
            "wasted_pixels_sum": max(0.0, sr_canvas_pixels - placed_pixels),
            "fill_ratio_weighted": placed_pixels / sr_canvas_pixels if sr_canvas_pixels > 0 else 0.0,
            "fill_ratio_mean": _mean([_to_float(row.get("fill_ratio")) for row in selected]),
            "bins_mean_per_gop": opened_bins / len(selected) if selected else 0.0,
            "placed_count_sum": sum(_to_int(row.get("num_placements", row.get("placed_candidate_count"))) for row in selected),
            "placed_count_mean_per_gop": _mean([
                float(_to_int(row.get("num_placements", row.get("placed_candidate_count"))))
                for row in selected
            ]),
            "raw_proposal_count_sum": raw_proposals,
            "raw_proposal_count_mean_per_gop": raw_proposals / len(selected) if selected else 0.0,
            "workload_density_raw_proposals_per_camera_frame": raw_proposals / total_camera_frame_count if total_camera_frame_count > 0 else 0.0,
        },
    }


def summarize_latency(rows: list[dict[str, Any]], *, tail_frames: int, deadline_ms: float) -> dict[str, Any]:
    selected, cutoff_frame_id = select_tail_frame_records(rows, tail_frames)
    main = [_to_float(row.get("main_path_latency_ms", row.get("frame_latency_ms"))) for row in selected]
    ready = [_to_float(row.get("ready_latency_ms")) for row in selected]
    wall = [_to_float(row.get("wall_latency_ms")) for row in selected]
    logical = [
        _to_float(row.get("logical_gop_latency_ms"))
        if row.get("logical_gop_latency_ms") not in (None, "")
        else _to_float(row.get("gop_tail_wait_ms")) + _to_float(row.get("main_path_latency_ms", row.get("frame_latency_ms")))
        for row in selected
    ]
    cpu = [_to_float(row.get("cpu_postprocess_ms")) for row in selected]
    miss_count = sum(1 for value in main if value > deadline_ms)

    per_camera: dict[str, dict[str, Any]] = {}
    cameras = sorted({str(row.get("camera_id", "")) for row in selected if row.get("camera_id")})
    for camera_id in cameras:
        values = [
            _to_float(row.get("main_path_latency_ms", row.get("frame_latency_ms")))
            for row in selected
            if str(row.get("camera_id")) == camera_id
        ]
        per_camera[camera_id] = {
            "frames": len(values),
            "p50_ms": _percentile(values, 0.50),
            "p95_ms": _percentile(values, 0.95),
            "p99_ms": _percentile(values, 0.99),
            "deadline_miss_rate": (
                sum(1 for value in values if value > deadline_ms) / len(values)
                if values else 0.0
            ),
        }

    return {
        "available": bool(selected),
        "tail_frames": int(tail_frames),
        "cutoff_frame_id": int(cutoff_frame_id),
        "per_camera_frames": len({str(row.get("frame_id", "")) for row in selected if row.get("frame_id")}),
        "total_camera_frames": len(selected),
        "deadline_ms": float(deadline_ms),
        "main_path": {
            "p50_ms": _percentile(main, 0.50),
            "p95_ms": _percentile(main, 0.95),
            "p99_ms": _percentile(main, 0.99),
            "deadline_miss_rate": miss_count / len(main) if main else 0.0,
            "deadline_miss_count": miss_count,
        },
        "ready": {
            "p50_ms": _percentile(ready, 0.50),
            "p95_ms": _percentile(ready, 0.95),
            "p99_ms": _percentile(ready, 0.99),
        },
        "wall": {
            "p95_ms": _percentile(wall, 0.95),
        },
        "logical_gop": {
            "p95_ms": _percentile(logical, 0.95),
        },
        "cpu_postprocess": {
            "p95_ms": _percentile(cpu, 0.95),
        },
        "per_camera": per_camera,
    }


def build_summary(
    *,
    output_dir: Path,
    runtime_stats_path: Path,
    frame_latency_path: Path,
    eval_csv_path: Path,
    tail_frames: int,
    deadline_ms: float,
    method: str | None,
    platform: str | None,
) -> dict[str, Any]:
    runtime_rows = load_runtime_stats(runtime_stats_path)
    latency_rows = load_frame_latency(frame_latency_path)
    runtime = summarize_runtime(runtime_rows, tail_frames=tail_frames)
    latency = summarize_latency(latency_rows, tail_frames=tail_frames, deadline_ms=deadline_ms)
    accuracy = load_eval_csv(eval_csv_path)
    overall_accuracy = accuracy.get("overall") or {}

    method_name = method or runtime.get("baseline_mode", "unknown")
    metadata = {
        "method": method_name,
        "platform": platform,
        "output_dir": str(output_dir),
        "tail_frames": int(tail_frames),
        "deadline_ms": float(deadline_ms),
        "gops": runtime["gops"],
        "per_camera_frames": runtime["per_camera_frames"],
        "total_camera_frames": runtime["total_camera_frames"],
        "detect_input_frames": runtime["detect_input_frames"],
        "streams": runtime["streams"],
        "cutoff_frame_id": runtime["cutoff_frame_id"],
    }
    quick_summary = {
        "method": method_name,
        "platform": platform,
        "f1": overall_accuracy.get("f1"),
        "precision": overall_accuracy.get("precision"),
        "recall": overall_accuracy.get("recall"),
        "camera_fps": runtime["throughput"]["camera_fps"],
        "streams": runtime["streams"],
        "main_path_p95_ms": latency["main_path"]["p95_ms"],
        "main_path_p99_ms": latency["main_path"]["p99_ms"],
        "deadline_miss_rate": latency["main_path"]["deadline_miss_rate"],
        "fill_ratio_weighted": runtime["sr_workload"]["fill_ratio_weighted"],
        "bins_sum": runtime["sr_workload"]["bins_sum"],
        "sr_canvas_pixels_sum": runtime["sr_workload"]["sr_canvas_pixels_sum"],
    }

    summary: dict[str, Any] = {
        "schema_version": 2,
        "metadata": metadata,
        "summary": quick_summary,
        "metrics": {
            "accuracy": accuracy,
            "throughput": runtime["throughput"],
            "latency": {
                "available": latency["available"],
                "main_path": latency["main_path"],
                "per_camera": latency["per_camera"],
            },
            "breakdown_ms": runtime["breakdown_ms"],
            "worker_ms": runtime["worker_ms"],
            "sr_workload": runtime["sr_workload"],
        },
        "diagnostics": {
            "sources": {
                "runtime_stats": str(runtime_stats_path),
                "frame_latency": str(frame_latency_path),
                "eval_csv": str(eval_csv_path),
            },
            "latency_debug": {
                "ready": latency["ready"],
                "wall": latency["wall"],
                "logical_gop": latency["logical_gop"],
                "cpu_postprocess": latency["cpu_postprocess"],
            },
        },
    }
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a standard RACE summary.json from an output directory.")
    parser.add_argument("output_dir", type=Path, help="RACE output directory containing runtime_stats.json.")
    parser.add_argument("--runtime_stats", type=Path, default=None)
    parser.add_argument("--frame_latency", type=Path, default=None)
    parser.add_argument("--eval_csv", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--tail_frames", type=int, default=DEFAULT_TAIL_FRAMES)
    parser.add_argument("--deadline_ms", type=float, default=DEFAULT_DEADLINE_MS)
    parser.add_argument("--method", default=None)
    parser.add_argument("--platform", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    runtime_stats = args.runtime_stats or output_dir / "runtime_stats.json"
    frame_latency = args.frame_latency or output_dir / "frame_latency.csv"
    eval_csv = args.eval_csv or output_dir / "eval_f1.csv"
    output = args.output or output_dir / "summary.json"

    summary = build_summary(
        output_dir=output_dir,
        runtime_stats_path=runtime_stats,
        frame_latency_path=frame_latency,
        eval_csv_path=eval_csv,
        tail_frames=args.tail_frames,
        deadline_ms=args.deadline_ms,
        method=args.method,
        platform=args.platform,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        "[RACE Summary JSON] "
        f"saved={output} "
        f"method={summary['summary']['method']} "
        f"camera_fps={summary['summary']['camera_fps']:.3f} "
        f"main_path_p95={summary['summary']['main_path_p95_ms']:.3f}ms "
        f"f1={summary['summary']['f1'] if summary['summary']['f1'] is not None else 'n/a'}"
    )


if __name__ == "__main__":
    main()
