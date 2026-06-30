# Full RACE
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

# RegenHance-static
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

# No cross-camera dedup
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

# Baselines
1. Frame-based
2. NEMO
3. NeuroScaler
4. RegenHance
5. RACE

# 需要的实验图
# Group A: End-to-End Effectiveness -> RACE 在不牺牲检测精度的情况下，提升系统吞吐并降低端到端延迟
1. F1 score vs throughput 散点图(Jetson Orin+5090)
2. Latency CDF -> 从frame_latency.csv读取main_path_latency_ms (Jetson Orin+5090)
3. Throughput breakdown (表格)
   Per-frame SR
   Selective frame SR
   RegenHance-static
   RACE w/o cross-camera dedup (不去除冗余，--baseline object_no_cross_camera_dedup)
   RACE
4. Latency percentile bar (deadline miss rate) method vs p50/p95的latency柱状图-> 10fps的视频单帧实时100ms, main_path_latency_ms > 100ms, 然后算在所有frame的百分比

# Group B: Multi-Stream Scalability -> Camera 越多，跨视角 redundancy 越明显，RACE 扩展性更好
1. Throughput vs streams RegenHance+RACE柱状图 (stream 1/2/3/4)
2. tail latency vs streams RegenHance+RACE折线图 (stream 1/2/3/4)
3. SR workload vs streams (SR pixels/placed pixels/bins/fill ratio) 暂定fill ratio 说明随着stream的扩展，RACE的设计SR浪费越少
4. Throughput vs workload density (density = raw_proposal_count/camera_frames_per_gop) 按gop统计low/medium/high分别占33%，然后看gop的吞吐量（frame/main_path_latency）

# Group C: Component-Wise Ablation
1. RACE component bar chart
    Raw proposal SR -pad到256x256然后逐个SR
    +packing 640x360/4batch下SR
    +Dedup 去除冗余 640x360/4batch下SR
    +Dynamic plan 256x256/不固定batch下SR (RACE)
2. Throughput vs CPU threads (1/4/8/12/16) 暂定
3. SR GPU usage vs baseline 柱状图-5个baseline (SR GPU time/main pipeline GPU time) 所有gop的两个时间总和的比值
4. Real-time CPU/GPU utilization