from __future__ import annotations

import argparse
from collections.abc import Sequence

from RACE.analysis.summarize_run import DEFAULT_DEADLINE_MS

BIN_AREA_640_360 = 640 * 360
BIN_AREA_256_256 = 256 * 256
SUPPORTED_SR_BATCH_SIZES = (1, 2, 3, 4, 5, 6, 7, 8)
THROUGHPUT_TAIL_FRAMES = 1500


def parse_batch_sizes(raw: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in raw.split(",") if item.strip())
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("batch sizes must be positive integers, e.g. 1,2,4,8")
    return values


def parse_class_ids(raw: str) -> tuple[int, ...] | None:
    value = raw.strip()
    if not value or value.lower() in {"all", "none", "*"}:
        return None
    class_ids = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not class_ids or any(class_id < 0 for class_id in class_ids):
        raise argparse.ArgumentTypeError("class ids must be non-negative integers, e.g. 2,5,7 or all")
    return tuple(sorted(set(class_ids)))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RACE GOP runtime pipeline")
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--homography_artifact", required=True)
    parser.add_argument(
        "--proposal_artifact",
        default=None,
        help="Optional output path to save online-generated proposal cache for debugging.",
    )
    parser.add_argument("--sr_model", required=True)
    parser.add_argument("--det_model", required=True)
    parser.add_argument(
        "--baseline",
        choices=("race", "object_no_cross_camera_dedup", "regenhance_static"),
        default="race",
        help="Pipeline variant to run. RegenHance-static uses all proposals, 16x16 MB selection, and fixed batch-4 SR.",
    )
    parser.add_argument(
        "--sr_latency_json",
        default="RACE/output_runtime_sr_batch_256/sr_latency.json",
        help="Benchmark JSON with mean SR latency per batch size. Used only with --sr_launch_policy profile.",
    )
    parser.add_argument(
        "--sr_launch_policy",
        choices=("exact", "profile"),
        default="exact",
        help="exact runs one engine matching the actual SR bin count; profile uses latency JSON to split batches.",
    )
    parser.add_argument("--output_dir", default="RACE/output_runtime")
    parser.add_argument(
        "--disable_save_outputs",
        action="store_true",
        help="Disable saving SR bin images and visualization frames for profiling.",
    )
    parser.add_argument("--gop", type=int, default=10)
    parser.add_argument(
        "--num_bins",
        type=int,
        default=4,
        help="Deprecated compatibility flag. Packing now opens bins on demand.",
    )
    parser.add_argument(
        "--max_sr_bins",
        type=int,
        default=8,
        help="Maximum number of SR bins admitted per GOP. Use 0 to disable the budget.",
    )
    parser.add_argument("--bin_width", type=int, default=None)
    parser.add_argument("--bin_height", type=int, default=None)
    parser.add_argument(
        "--sr_batch_sizes",
        type=parse_batch_sizes,
        default=None,
        help="Comma-separated SR batch sizes to load, e.g. 1,2,4,8.",
    )
    parser.add_argument(
        "--disable_cross_camera_dedup",
        action="store_true",
        help="Run the object-level no-dedup baseline: each proposal is enhanced independently.",
    )
    parser.add_argument("--regenhance_mb_size", type=int, default=16)
    parser.add_argument("--regenhance_sr_batch_size", type=int, default=4)
    parser.add_argument(
        "--latency_fps",
        type=float,
        default=10.0,
        help="Video FPS used to convert GOP-internal frame offsets into logical frame latency.",
    )
    parser.add_argument("--conf_thresh", type=float, default=0.5)
    parser.add_argument(
        "--class_ids",
        type=parse_class_ids,
        default=(2, 5, 7),
        help="Comma-separated detector COCO class ids to keep. Use `all` to disable class filtering.",
    )
    parser.add_argument(
        "--gt_dir",
        default=None,
        help="Optional aligned GT directory. When set, eval_f1.csv is generated and merged into summary.json.",
    )
    parser.add_argument("--eval_iou_thresh", type=float, default=0.5)
    parser.add_argument("--eval_score_thresh", type=float, default=0.0)
    parser.add_argument(
        "--eval_nms_iou_thresh",
        type=float,
        default=0.5,
        help="Class-agnostic eval-side NMS IoU threshold. Use <=0 to disable.",
    )
    parser.add_argument(
        "--eval_class_ids",
        default=None,
        help="Optional eval-side class id filter. Usually leave unset because detect_infer.py already filters.",
    )
    parser.add_argument("--eval_cameras", default=None, help="Optional comma-separated camera ids, e.g. c001,c002.")
    parser.add_argument("--eval_start_frame", type=int, default=None)
    parser.add_argument("--eval_end_frame", type=int, default=None)
    parser.add_argument(
        "--eval_include_gt_only",
        action="store_true",
        help="Also count GT-only frame/camera pairs as FN during automatic evaluation.",
    )
    parser.add_argument(
        "--eval_output_csv",
        default=None,
        help="Optional eval CSV path. Defaults to <output_dir>/eval_f1.csv.",
    )
    parser.add_argument(
        "--summary_output",
        default=None,
        help="Optional summary JSON path. Defaults to <output_dir>/summary.json.",
    )
    parser.add_argument("--summary_tail_frames", type=int, default=THROUGHPUT_TAIL_FRAMES)
    parser.add_argument("--summary_deadline_ms", type=float, default=DEFAULT_DEADLINE_MS)
    parser.add_argument("--platform", default=None, help="Optional platform tag saved into summary.json, e.g. jetson or rtx5090.")
    return parser.parse_args(argv)


def normalize_run_args(args: argparse.Namespace) -> argparse.Namespace:
    """Apply baseline-specific runtime defaults after CLI parsing."""

    if args.disable_cross_camera_dedup and args.baseline == "race":
        args.baseline = "object_no_cross_camera_dedup"

    if args.baseline == "regenhance_static":
        args.bin_width = 640 if args.bin_width is None else args.bin_width
        args.bin_height = 360 if args.bin_height is None else args.bin_height
        args.sr_batch_sizes = (
            (args.regenhance_sr_batch_size,)
            if args.sr_batch_sizes is None else args.sr_batch_sizes
        )
        args.sr_launch_policy = "exact"
    else:
        args.bin_width = 256 if args.bin_width is None else args.bin_width
        args.bin_height = 256 if args.bin_height is None else args.bin_height
        args.sr_batch_sizes = (
            SUPPORTED_SR_BATCH_SIZES
            if args.sr_batch_sizes is None else args.sr_batch_sizes
        )
    return args


def format_run_config(args: argparse.Namespace) -> str:
    """Return the single-line runtime config summary printed at startup."""

    return (
        "[RACE Config] "
        f"baseline={args.baseline} "
        f"bin_size={args.bin_width}x{args.bin_height} "
        f"sr_batch_sizes={list(args.sr_batch_sizes)} "
        f"sr_launch_policy={args.sr_launch_policy} "
        f"regenhance_mb={args.regenhance_mb_size} "
        f"regenhance_sr_batch={args.regenhance_sr_batch_size} "
        f"latency_fps={args.latency_fps} "
        f"sr_model={args.sr_model} "
        f"det_conf={args.conf_thresh} "
        f"det_class_ids={args.class_ids if args.class_ids is not None else 'all'} "
        "frame_transfer=direct"
    )
