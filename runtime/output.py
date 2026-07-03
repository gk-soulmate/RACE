from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

from RACE.artifacts import Proposal, save_proposal_artifact
from RACE.analysis.eval_detections import evaluate, load_gt, load_predictions, parse_int_set, write_csv
from RACE.analysis.summarize_run import DEFAULT_DEADLINE_MS, build_summary

DEFAULT_EVAL_IOU_THRESH = 0.2
DEFAULT_EVAL_SCORE_THRESH = 0.0
DEFAULT_EVAL_NMS_IOU_THRESH = 0.0
DEFAULT_EVAL_CLASS_IDS: str | None = "1,2,3,5,6,7"
DEFAULT_EVAL_CAMERAS: str | None = None
# Match the paper evaluation window: frames 1..300 warm up the background
# model, and only frames 301..1800 are scored. A non-None frame range also
# makes eval_detections include GT-only frames, so missed detections count as FN.
DEFAULT_EVAL_START_FRAME: int | None = 301
DEFAULT_EVAL_END_FRAME: int | None = 1800
DEFAULT_EVAL_INCLUDE_GT_ONLY = False
DEFAULT_SUMMARY_TAIL_FRAMES = 1500


def write_runtime_outputs(
    *,
    output_dir: str | Path,
    runtime_stats: list[dict[str, Any]],
    detection_records: list[dict[str, Any]],
    frame_latency_records: list[dict[str, Any]],
    proposal_cache_path: str | Path | None = None,
    generated_proposals: Iterable[Proposal | dict[str, Any]] | None = None,
    cameras: list[str] | tuple[str, ...] | None = None,
    warmup_frames: int | None = None,
    frame_size: tuple[int, int] = (640, 360),
) -> None:
    """Write standard RACE runtime artifacts into an output directory."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    (output_path / "runtime_stats.json").write_text(
        json.dumps(runtime_stats, indent=2),
        encoding="utf-8",
    )
    (output_path / "detections.json").write_text(
        json.dumps(detection_records, indent=2),
        encoding="utf-8",
    )
    (output_path / "frame_latency.json").write_text(
        json.dumps(frame_latency_records, indent=2),
        encoding="utf-8",
    )

    frame_latency_csv_path = output_path / "frame_latency.csv"
    if frame_latency_records:
        fieldnames = list(frame_latency_records[0].keys())
        with frame_latency_csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(frame_latency_records)
    else:
        frame_latency_csv_path.write_text("", encoding="utf-8")

    if proposal_cache_path and generated_proposals is not None:
        save_proposal_artifact(
            str(proposal_cache_path),
            generated_proposals,
            cameras=list(cameras or []),
            frame_size=frame_size,
            metadata={
                "mode": "online_generated_runtime_cache",
                "warmup_frames": warmup_frames,
            },
        )


def run_detection_eval_if_requested(args: Any) -> Path | None:
    """Evaluate detections against GT when --gt_dir is provided."""

    if not args.gt_dir:
        return None

    output_dir = Path(args.output_dir)
    detections_path = output_dir / "detections.json"
    eval_csv_path = output_dir / "eval_f1.csv"
    gt_dir = Path(args.gt_dir)
    if not detections_path.exists():
        raise FileNotFoundError(f"Missing detections for evaluation: {detections_path}")
    if not gt_dir.exists():
        raise FileNotFoundError(f"Missing GT directory for evaluation: {gt_dir}")

    args_cameras = getattr(args, "cameras", None)
    cameras = set(args_cameras) if args_cameras else (
        {item.strip() for item in DEFAULT_EVAL_CAMERAS.split(",") if item.strip()}
        if DEFAULT_EVAL_CAMERAS else None
    )
    class_ids = parse_int_set(getattr(args, "class_ids", DEFAULT_EVAL_CLASS_IDS))
    iou_thresh = float(getattr(args, "eval_iou_thresh", DEFAULT_EVAL_IOU_THRESH))
    nms_iou_thresh = DEFAULT_EVAL_NMS_IOU_THRESH if DEFAULT_EVAL_NMS_IOU_THRESH > 0.0 else None
    gt = load_gt(gt_dir, cameras=cameras)
    predictions = load_predictions(
        detections_path,
        cameras=cameras,
        class_ids=class_ids,
        score_thresh=DEFAULT_EVAL_SCORE_THRESH,
        nms_iou_thresh=nms_iou_thresh,
    )
    overall, per_camera = evaluate(
        gt,
        predictions,
        iou_thresh=iou_thresh,
        start_frame=DEFAULT_EVAL_START_FRAME,
        end_frame=DEFAULT_EVAL_END_FRAME,
        include_gt_only=DEFAULT_EVAL_INCLUDE_GT_ONLY,
    )
    write_csv(eval_csv_path, overall, per_camera)

    print(
        "[Eval Detections] "
        f"gt_dir={gt_dir} "
        f"detections={detections_path} "
        f"iou={iou_thresh:.2f} "
        f"nms_iou={nms_iou_thresh if nms_iou_thresh is not None else 'off'} "
        f"score_thresh={DEFAULT_EVAL_SCORE_THRESH:.2f}"
    )
    print(
        "[Eval Detections] "
        f"frames={overall['frames']} "
        f"gt_boxes={overall['gt_boxes']} "
        f"pred_boxes={overall['pred_boxes']} "
        f"TP={overall['tp']} FP={overall['fp']} FN={overall['fn']} "
        f"precision={overall['precision']:.4f} "
        f"recall={overall['recall']:.4f} "
        f"F1={overall['f1']:.4f}"
    )
    for camera_id, metrics in per_camera.items():
        print(
            f"[Eval Detections:{camera_id}] "
            f"frames={metrics['frames']} "
            f"TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']} "
            f"precision={metrics['precision']:.4f} "
            f"recall={metrics['recall']:.4f} "
            f"F1={metrics['f1']:.4f}"
        )
    print(f"[Eval Detections] CSV saved: {eval_csv_path}")
    return eval_csv_path


def write_run_summary(args: Any, eval_csv_path: Path | None) -> Path:
    """Build the standard summary.json for this run output directory."""

    output_dir = Path(args.output_dir)
    summary_path = output_dir / "summary.json"
    summary = build_summary(
        output_dir=output_dir,
        runtime_stats_path=output_dir / "runtime_stats.json",
        frame_latency_path=output_dir / "frame_latency.csv",
        eval_csv_path=eval_csv_path or output_dir / "eval_f1.csv",
        tail_frames=DEFAULT_SUMMARY_TAIL_FRAMES,
        deadline_ms=DEFAULT_DEADLINE_MS,
        method=args.baseline,
        platform=args.platform,
    )
    if getattr(args, "cameras", None):
        summary["metadata"]["cameras"] = list(args.cameras)
        summary["summary"]["streams"] = len(args.cameras)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        "[RACE Summary JSON] "
        f"saved={summary_path} "
        f"method={summary['summary']['method']} "
        f"camera_fps={summary['summary']['camera_fps']:.3f} "
        f"main_path_p95={summary['summary']['main_path_p95_ms']:.3f}ms "
        f"f1={summary['summary']['f1'] if summary['summary']['f1'] is not None else 'n/a'}"
    )
    return summary_path
