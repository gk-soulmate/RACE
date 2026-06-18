# RACE

RACE is a redundancy-aware video analytics pipeline for multi-camera edge deployments. It reduces unnecessary neural enhancement work by matching redundant objects across camera views, selecting one useful view for enhancement, compactly packing selected object regions, and then running super-resolution and object detection on the GPU.

The project is currently built around four synchronized traffic camera streams and evaluates the tradeoff between detection quality, throughput, and latency under resource-constrained edge settings.

## Highlights

- Online proposal generation with background subtraction.
- Cross-camera proposal matching using offline homography calibration.
- Object-level best-view selection and importance ranking.
- Compact object packing for efficient batched SR inference.
- TensorRT-based SR and YOLO detection pipeline.
- Baseline support for RACE, no cross-camera deduplication, and RegenHance-static.
- Runtime summaries, detection outputs, frame latency records, and F1 evaluation.

## Repository Layout

```text
RACE/
  run_pipeline.py          # Main CLI entry
  config.py                # CLI arguments and baseline defaults
  core.py                  # Core ranking, packing, blending utilities
  detect_infer.py          # TensorRT YOLO detector wrapper
  sr_infer.py              # SR TensorRT wrapper helpers
  homography_fitting.py    # Offline homography artifact generation
  proposal_generation.py   # Proposal generation/debug script

  runtime/                 # GOP orchestration, workers, GPU pipeline, outputs
  planning/                # RACE, no-dedup, and RegenHance-static planners
  analysis/                # Detection evaluation and run summarization
  motivation/              # Motivation experiments and plotting scripts
  benchmark/               # SR benchmark scripts
  artifacts/               # Runtime calibration artifacts
```

## Quick Start

Run the default RACE pipeline:

```bash
python RACE/run_pipeline.py \
  --video_dir ./dataset_preprocessing/aligned_videos_640 \
  --homography_artifact ./RACE/artifacts/homography.json \
  --sr_model ./temp_model/EDSR_256_b8.engine \
  --det_model ./temp_model/yolo11n_1920x1088_nms.engine \
  --output_dir ./RACE/output_runtime \
  --disable_save_outputs
```

Run RegenHance-static:

```bash
python RACE/run_pipeline.py \
  --baseline regenhance_static \
  --video_dir ./dataset_preprocessing/aligned_videos_640 \
  --homography_artifact ./RACE/artifacts/homography.json \
  --sr_model ./temp_model/EDSR_256_b4.engine \
  --det_model ./temp_model/yolo11n_1920x1088_nms.engine \
  --output_dir ./RACE/output_runtime_regenhance \
  --disable_save_outputs
```

Run RACE with automatic F1 evaluation:

```bash
python RACE/run_pipeline.py \
  --video_dir ./dataset_preprocessing/aligned_videos_640 \
  --homography_artifact ./RACE/artifacts/homography.json \
  --sr_model ./temp_model/EDSR_256_b8.engine \
  --det_model ./temp_model/yolo11n_1920x1088_nms.engine \
  --output_dir ./RACE/output_runtime_eval \
  --gt_dir ./dataset_preprocessing/aligned_gt_1920 \
  --disable_save_outputs
```

## Outputs

Each run writes analysis-friendly artifacts under `--output_dir`:

- `runtime_stats.json`: per-GOP runtime and workload statistics.
- `detections.json`: per-frame detection results.
- `frame_latency.csv` / `frame_latency.json`: frame-level latency records.
- `eval_f1.csv`: detection F1 results when `--gt_dir` is provided.
- `summary.json`: compact run summary for plotting and comparison.

## Baselines

Use `--baseline` to switch the runtime planner:

- `race`: cross-camera deduplication, best-view ranking, and compact packing.
- `object_no_cross_camera_dedup`: each proposal is treated independently.
- `regenhance_static`: MB-based static planning with fixed SR batch size.

RACE uses profile-based adaptive SR batching by default. It loads a compact set of fixed-batch TensorRT engines, typically `{1, 2, 4, 8}`, and uses measured latency from `--sr_latency_json` to split each GOP's SR bins into the fastest launch plan.

## Notes

Large generated outputs, TensorRT engines, ONNX files, and profiling artifacts are intentionally excluded from normal commits. Keep experiment outputs under `output_runtime*` directories and regenerate figures from the scripts in `motivation/` or `analysis/`.
