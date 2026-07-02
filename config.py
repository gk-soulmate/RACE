from __future__ import annotations

import argparse
from collections.abc import Sequence

BIN_AREA_640_360 = 640 * 360
BIN_AREA_256_256 = 256 * 256
SUPPORTED_SR_BATCH_SIZES = (1, 2, 4, 8)
RAW_PROPOSAL_SR_BATCH_SIZE = 8
THROUGHPUT_TAIL_FRAMES = 1500
RACE_SR_LAUNCH_POLICY = "profile"
REGENHANCE_SR_LAUNCH_POLICY = "exact"
RAW_PROPOSAL_SR_LAUNCH_POLICY = "fixed8"
DEFAULT_LATENCY_FPS = 10.0


def parse_camera_ids(value: str | None) -> tuple[str, ...] | None:
    """Parse a comma-separated camera subset, preserving user order."""

    if value is None:
        return None
    cameras = tuple(item.strip() for item in value.split(",") if item.strip())
    return cameras or None


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RACE GOP runtime pipeline")
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--homography_artifact", required=True)
    parser.add_argument(
        "--camera_ids",
        default=None,
        help="Deprecated alias for --cameras.",
    )
    parser.add_argument("--sr_model", required=True)
    parser.add_argument("--det_model", required=True)
    parser.add_argument(
        "--cameras",
        default=None,
        help=(
            "Optional comma-separated camera subset, e.g. c001,c002. "
            "When omitted, all cameras in the homography artifact are used."
        ),
    )
    parser.add_argument(
        "--baseline",
        choices=(
            "race",
            "object_no_cross_camera_dedup",
            "regenhance_static",
            "raw_proposal_sr",
            "race_no_compact_packing",
        ),
        default="race",
        help=(
            "Pipeline variant to run. RegenHance-static uses all proposals, "
            "16x16 MB selection, and fixed batch-4 SR. raw_proposal_sr "
            "enhances top-N raw proposals independently with fixed batch-8 SR. "
            "race_no_compact_packing keeps RACE dedup/ranking/admission but gives "
            "each selected candidate its own SR bin."
        ),
    )
    parser.add_argument(
        "--raw_budget_stats",
        default=None,
        help=(
            "Full RACE runtime_stats.json used by raw_proposal_sr. "
            "For each GOP, num_placements defines the number of raw proposals to enhance."
        ),
    )
    parser.add_argument(
        "--sr_latency_json",
        default="RACE/output_runtime_sr_batch_256/sr_latency.json",
        help="Benchmark JSON with mean SR latency per batch size. Used by the default profile launch policy.",
    )
    parser.add_argument("--output_dir", default="RACE/output_runtime")
    parser.add_argument(
        "--disable_save_outputs",
        action="store_true",
        help="Disable saving SR bin images and visualization frames for profiling.",
    )
    parser.add_argument("--gop", type=int, default=10)
    parser.add_argument(
        "--max_sr_bins",
        type=int,
        default=8,
        help="Maximum number of SR bins admitted per GOP. Use 0 to disable the budget.",
    )
    parser.add_argument("--bin_width", type=int, default=None)
    parser.add_argument("--bin_height", type=int, default=None)
    parser.add_argument("--regenhance_mb_size", type=int, default=16)
    parser.add_argument("--regenhance_sr_batch_size", type=int, default=4)
    parser.add_argument(
        "--cpu_threads",
        type=int,
        default=None,
        help="Optional CPU thread hint for OpenCV/PyTorch/BLAS-backed stages.",
    )
    parser.add_argument("--conf_thresh", type=float, default=0.4)
    parser.add_argument("--class_ids", default="1,2,3,5,6,7")
    parser.add_argument("--eval_iou_thresh", type=float, default=0.2)
    parser.add_argument(
        "--gt_dir",
        default="dataset_preprocessing/baseline_gt_1080_yolov26_conf0.6",
        help="Optional aligned GT directory. When set, eval_f1.csv is generated and merged into summary.json.",
    )
    parser.add_argument("--platform", default=None, help="Optional platform tag saved into summary.json, e.g. jetson or rtx5090.")
    return parser.parse_args(argv)


def normalize_run_args(args: argparse.Namespace) -> argparse.Namespace:
    """Apply baseline-specific runtime defaults after CLI parsing."""

    args.cameras = parse_camera_ids(args.cameras if args.cameras is not None else args.camera_ids)
    if args.baseline == "regenhance_static":
        args.bin_width = 640 if args.bin_width is None else args.bin_width
        args.bin_height = 360 if args.bin_height is None else args.bin_height
        args.sr_batch_sizes = (args.regenhance_sr_batch_size,)
        args.sr_launch_policy = REGENHANCE_SR_LAUNCH_POLICY
    elif args.baseline == "raw_proposal_sr":
        args.bin_width = 256 if args.bin_width is None else args.bin_width
        args.bin_height = 256 if args.bin_height is None else args.bin_height
        args.sr_batch_sizes = (RAW_PROPOSAL_SR_BATCH_SIZE,)
        args.sr_launch_policy = RAW_PROPOSAL_SR_LAUNCH_POLICY
        if not args.raw_budget_stats:
            raise ValueError(
                "--baseline raw_proposal_sr requires --raw_budget_stats "
                "from a Full RACE run so each GOP enhances the same number of targets."
            )
    else:
        args.bin_width = 256 if args.bin_width is None else args.bin_width
        args.bin_height = 256 if args.bin_height is None else args.bin_height
        args.sr_batch_sizes = SUPPORTED_SR_BATCH_SIZES
        args.sr_launch_policy = RACE_SR_LAUNCH_POLICY
    args.latency_fps = DEFAULT_LATENCY_FPS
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
        f"cpu_threads={args.cpu_threads if args.cpu_threads else 'default'} "
        f"latency_fps={args.latency_fps} "
        f"cameras={','.join(args.cameras) if args.cameras else 'all'} "
        f"sr_model={args.sr_model} "
        f"det_conf={args.conf_thresh} "
        f"raw_budget_stats={args.raw_budget_stats} "
        "frame_transfer=direct"
    )
