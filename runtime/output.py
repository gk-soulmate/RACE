from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

from RACE.artifacts import Proposal, save_proposal_artifact
from RACE.analysis.eval_detections import evaluate, load_gt, load_predictions, parse_int_set, write_csv
from RACE.analysis.summarize_run import build_summary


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
    eval_csv_path = Path(args.eval_output_csv) if args.eval_output_csv else output_dir / "eval_f1.csv"
    gt_dir = Path(args.gt_dir)
    if not detections_path.exists():
        raise FileNotFoundError(f"Missing detections for evaluation: {detections_path}")
    if not gt_dir.exists():
        raise FileNotFoundError(f"Missing GT directory for evaluation: {gt_dir}")

    cameras = {item.strip() for item in args.eval_cameras.split(",") if item.strip()} if args.eval_cameras else None
    class_ids = parse_int_set(args.eval_class_ids)
    nms_iou_thresh = args.eval_nms_iou_thresh if args.eval_nms_iou_thresh > 0.0 else None
    gt = load_gt(gt_dir, cameras=cameras)
    predictions = load_predictions(
        detections_path,
        cameras=cameras,
        class_ids=class_ids,
        score_thresh=args.eval_score_thresh,
        nms_iou_thresh=nms_iou_thresh,
    )
    overall, per_camera = evaluate(
        gt,
        predictions,
        iou_thresh=args.eval_iou_thresh,
        start_frame=args.eval_start_frame,
        end_frame=args.eval_end_frame,
        include_gt_only=args.eval_include_gt_only,
    )
    write_csv(eval_csv_path, overall, per_camera)

    print(
        "[Eval Detections] "
        f"gt_dir={gt_dir} "
        f"detections={detections_path} "
        f"iou={args.eval_iou_thresh:.2f} "
        f"nms_iou={nms_iou_thresh if nms_iou_thresh is not None else 'off'} "
        f"score_thresh={args.eval_score_thresh:.2f}"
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
    summary_path = Path(args.summary_output) if args.summary_output else output_dir / "summary.json"
    summary = build_summary(
        output_dir=output_dir,
        runtime_stats_path=output_dir / "runtime_stats.json",
        frame_latency_path=output_dir / "frame_latency.csv",
        eval_csv_path=eval_csv_path or output_dir / "eval_f1.csv",
        tail_frames=args.summary_tail_frames,
        deadline_ms=args.summary_deadline_ms,
        method=args.baseline,
        platform=args.platform,
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        "[RACE Summary JSON] "
        f"saved={summary_path} "
        f"method={summary['summary']['method']} "
        f"video_fps={summary['summary']['video_fps']:.3f} "
        f"main_path_p95={summary['summary']['main_path_p95_ms']:.3f}ms "
        f"f1={summary['summary']['f1'] if summary['summary']['f1'] is not None else 'n/a'}"
    )
    return summary_path
