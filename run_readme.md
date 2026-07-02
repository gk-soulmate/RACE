## Pipeline Commands

### Full RACE

```bash
python RACE/run_pipeline.py \
  --baseline race \
  --video_dir ./dataset/aligned_videos_640 \
  --homography_artifact ./RACE/artifacts/homography.json \
  --sr_model ./temp_model/EDSR_256_b8.engine \
  --det_model ./temp_model/yolo11n_1920x1088_nms.engine \
  --output_dir ./RACE/results/jetson/race_s4 \
  --gt_dir ./dataset/aligned_gt_1920 \
  --platform jetson \
  --disable_save_outputs
```

### RegenHance-static

```bash
python RACE/run_pipeline.py \
  --baseline regenhance_static \
  --video_dir ./dataset/aligned_videos_640 \
  --homography_artifact ./RACE/artifacts/homography.json \
  --sr_model ./temp_model/EDSR_b4.engine \
  --det_model ./temp_model/yolo11n_1920x1088_nms.engine \
  --output_dir ./RACE/results/jetson/regenhance_s4 \
  --gt_dir ./dataset/aligned_gt_1920 \
  --platform jetson \
  --disable_save_outputs
```

### Multi-Stream Scalability

Use `--cameras` to run a camera subset for Group B. Omit `--cameras` for the
default four-stream run.

```bash
python RACE/run_pipeline.py \
  --baseline race \
  --cameras c001,c002 \
  --video_dir ./dataset/aligned_videos_640 \
  --homography_artifact ./RACE/artifacts/homography.json \
  --sr_model ./temp_model/EDSR_256_b8.engine \
  --det_model ./temp_model/yolo11n_1920x1088_nms.engine \
  --output_dir ./RACE/results/jetson/race_s2 \
  --gt_dir ./dataset/aligned_gt_1920 \
  --platform jetson \
  --disable_save_outputs
```

For 1/3/4 streams, change `--cameras` to `c001`, `c001,c002,c003`, or omit
the option for all cameras. For RegenHance-static, use the same camera subsets
and replace `--baseline`, `--sr_model`, and `--output_dir` with the
RegenHance-static settings shown above.

### RACE Without Cross-Camera Deduplication

```bash
python RACE/run_pipeline.py \
  --baseline object_no_cross_camera_dedup \
  --video_dir ./dataset_preprocessing/aligned_videos_640 \
  --homography_artifact ./RACE/artifacts/homography.json \
  --sr_model ./temp_model/EDSR_256_b8.engine \
  --det_model ./temp_model/yolo11n_1920x1088_nms.engine \
  --output_dir ./RACE/results/jetson/no_dedup_s4 \
  --gt_dir ./dataset_preprocessing/aligned_gt_1920 \
  --platform jetson \
  --disable_save_outputs
```

### Raw Proposal SR

Run Full RACE first and use its `runtime_stats.json` as the per-GOP target
budget. For GOP `k`, `raw_proposal_sr` enhances the same number of targets as
Full RACE placed in GOP `k`.

```bash
python RACE/run_pipeline.py \
  --baseline raw_proposal_sr \
  --raw_budget_stats ./RACE/output_runtime_race_budget/runtime_stats.json \
  --video_dir ./dataset_preprocessing/aligned_videos_640 \
  --homography_artifact ./RACE/artifacts/homography.json \
  --sr_model ./temp_model/EDSR_256_b8.engine \
  --det_model ./temp_model/yolo11n_1920x1088_nms.engine \
  --output_dir ./RACE/output_runtime_raw_proposal_sr \
  --gt_dir ./dataset_preprocessing/aligned_gt_1920 \
  --disable_save_outputs
```

## Baselines

| Baseline | Description |
|---|---|
| Frame-based SR | Enhance every frame before detection. |
| NEMO | Frame selection based neural enhancement baseline. |
| NeuroScaler | Selective frame enhancement baseline. |
| RegenHance-static | MB-based static region enhancement baseline. |
| RACE | Cross-camera deduplication, compact packing, and dynamic SR planning. |

## Planned Figures

### Group A: End-to-End Effectiveness

Goal: show that RACE improves throughput and latency without sacrificing
detection accuracy.

| Figure | Plot Type | Notes |
|---|---|---|
| F1 score vs throughput | Scatter | Run on Jetson Orin and RTX 5090. |
| Latency CDF | CDF | Read `main_path_latency_ms` from `frame_latency.csv`. |
| Throughput breakdown | Table or bar chart | Compare Per-frame SR, Selective SR, RegenHance-static, RACE w/o dedup, and RACE. |
| Latency percentile and deadline miss rate | Bar + marker | Use p50/p95 latency and 100 ms deadline for 10 FPS video. |

Deadline miss rate:

```text
deadline_miss_rate = count(main_path_latency_ms > 100 ms) / total_frames
```

### Group B: Multi-Stream Scalability

Goal: show that RACE benefits more as cross-camera redundancy increases.

| Figure | Plot Type | Notes |
|---|---|---|
| Throughput vs streams | Line or grouped bar | Compare RegenHance-static and RACE for 1/2/3/4 streams. |
| Tail latency vs streams | Line | Plot p95 latency for 1/2/3/4 streams. |
| SR workload vs streams | Bar or line | Track SR pixels, placed pixels, bins, and fill ratio. |
| Throughput or fill ratio vs workload density | Grouped bar | Density is `raw_proposal_count / camera_frames_per_gop`. |

For workload density, group GOPs into Low / Medium / High buckets and aggregate
within each bucket.

### Group C: Component-Wise Ablation

Goal: show that RACE's gains come from complementary components rather than a
single engineering optimization.

| Figure | Plot Type | Notes |
|---|---|---|
| RACE component bar chart | Bar | Compare Raw proposal SR, No cross-camera dedup, Static plan, and Full RACE. |
| Throughput vs CPU threads | Line | Planned microbenchmark for ROI extraction scaling. |
| SR GPU usage vs baseline | Bar | Use accumulated SR time divided by accumulated GPU pipeline time. |
| Real-time CPU/GPU utilization | Timeline | Collect platform utilization during end-to-end runs. |

Suggested component chain:

```text
Raw proposal SR:
  pad each selected proposal to 256x256 and run fixed batch-8 SR

No cross-camera dedup:
  --baseline object_no_cross_camera_dedup

Static plan:
  --baseline regenhance_static

Full RACE:
  --baseline race
```

SR GPU time share:

```text
sr_gpu_time_share =
  sum(sr_seconds) /
  sum(detect_frame_h2d_seconds
      + detect_frame_gpu_convert_seconds
      + sr_seconds
      + detect_blend_seconds
      + detect_seconds)
```
