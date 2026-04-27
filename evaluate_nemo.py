"""
Evaluate NEMO inside the engorgio container.

This script intentionally does not import NEMO's TensorFlow/Python modules. It
only consumes artifacts already produced by the NEMO reproduction:
  - VP9 LR video
  - NEMO cache profile
  - offline SR raw frames for the NEMO DNN
  - vpxdec_nemo_ver2_x86

Then it uses the engorgio container's YOLO/TensorRT stack to compute F1 and FPS.
"""
import argparse
import contextlib
import glob
import io
import json
import logging
import os
import struct
import subprocess
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
from ultralytics import YOLO


os.environ["YOLO_VERBOSE"] = "False"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
logging.getLogger("ultralytics").setLevel(logging.ERROR)


ENGORGIO_BASE = "/workspace/research/engorgio"
NEMO_BASE = "/workspace/research/Nemo"


def first_existing(paths):
    for path in paths:
        if path and os.path.exists(path):
            return path
    return None


def parse_args():
    default_nemo_code = first_existing([
        os.path.join(NEMO_BASE, "nemo"),
        "/workspace/Nemo/nemo",
        "/home/xinyan/Nemo/nemo",
    ]) or os.path.join(NEMO_BASE, "nemo")
    default_nemo_data = first_existing([
        os.path.join(NEMO_BASE, "nemo-data"),
        "/workspace/Nemo/nemo-data",
        "/home/xinyan/Nemo/nemo-data",
    ]) or os.path.join(NEMO_BASE, "nemo-data")
    default_vpxdec = first_existing([
        os.path.join(default_nemo_code, "third_party/libvpx/bin/vpxdec_nemo_ver2_x86"),
        os.path.join(ENGORGIO_BASE, "third_party/libvpx-nemo/bin/vpxdec_nemo_ver2"),
        "/home/xinyan/Nemo/nemo/third_party/libvpx/bin/vpxdec_nemo_ver2_x86",
        "/home/xinyan/engorgio/third_party/libvpx-nemo/bin/vpxdec_nemo_ver2",
    ])
    default_gt = first_existing([
        os.path.join(ENGORGIO_BASE, "dataset/traffic/traffic_webm_x3_gt_v26_0.6.txt"),
        os.path.join(ENGORGIO_BASE, "dataset/traffic/traffic_webm_x3_gt_v26.txt"),
        "/home/xinyan/engorgio/dataset/traffic/traffic_webm_x3_gt_v26_0.6.txt",
        "/home/xinyan/engorgio/dataset/traffic/traffic_webm_x3_gt_v26.txt",
    ])
    default_yolo = first_existing([
        os.path.join(ENGORGIO_BASE, "temp_model/yolov5nu.engine"),
        os.path.join(ENGORGIO_BASE, "temp_model/yolov5nu.pt"),
        "/home/xinyan/engorgio/temp_model/yolov5nu.engine",
        "/home/xinyan/engorgio/temp_model/yolov5nu.pt",
    ])
    default_output_dir = first_existing([
        os.path.join(ENGORGIO_BASE, "results"),
        "/home/xinyan/engorgio/results",
    ]) or os.path.join(ENGORGIO_BASE, "results")

    parser = argparse.ArgumentParser(
        description="Measure NEMO throughput and detection F1 from engorgio container."
    )
    parser.add_argument("--nemo-code-root", default=default_nemo_code)
    parser.add_argument("--nemo-data-root", default=default_nemo_data)
    parser.add_argument("--content", default="my_video")
    parser.add_argument("--lr-video-name", default="360p_1024kbps_s0_d180.webm")
    parser.add_argument("--dnn-name", default="NEMO_S_B4_F29_S3_deconv")
    parser.add_argument("--profile-name", default="nemo_0.5")
    parser.add_argument("--vpxdec", default=default_vpxdec)
    parser.add_argument("--gt", default=default_gt)
    parser.add_argument("--yolo-model", default=default_yolo)
    parser.add_argument("--output-dir", default=default_output_dir)

    parser.add_argument("--lr-width", type=int, default=640)
    parser.add_argument("--lr-height", type=int, default=360)
    parser.add_argument("--hr-width", type=int, default=1920)
    parser.add_argument("--hr-height", type=int, default=1080)
    parser.add_argument("--yolo-infer-width", type=int, default=640)
    parser.add_argument("--yolo-infer-height", type=int, default=360)
    parser.add_argument("--max-frames", type=int, default=1800)
    parser.add_argument("--skip", type=int, default=0)

    parser.add_argument("--iou-threshold", type=float, default=0.2)
    parser.add_argument("--conf-threshold", type=float, default=0.5)
    parser.add_argument("--yolo-batch", type=int, default=64)
    parser.add_argument("--vehicle-classes", default="1,2,3,5,7")

    parser.add_argument("--check-only", action="store_true",
                        help="Only validate paths/artifacts; do not run vpxdec or YOLO.")
    return parser.parse_args()


def require_file(path, description):
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"{description} not found: {path}")
    return path


def require_dir(path, description):
    if not path or not os.path.isdir(path):
        raise FileNotFoundError(f"{description} not found: {path}")
    return path


def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def get_num_threads(resolution):
    import math

    tile_size = 256
    if resolution >= tile_size:
        num_tiles = resolution // tile_size
        log_num_tiles = math.floor(math.log(num_tiles, 2))
        return (2 ** log_num_tiles) * 2
    return 2


def get_frames(frame_dir, max_frames):
    files = sorted(glob.glob(os.path.join(frame_dir, "*.raw")))
    files = [f for f in files if "_" not in os.path.basename(f).split(".")[0]]
    return files[:max_frames]


def count_profile_anchors(profile_path, limit=None):
    with open(profile_path, "rb") as f:
        data = f.read()
    if len(data) < 4:
        return 0, 0

    dummy_bits = struct.unpack("=I", data[:4])[0]
    bits = []
    for byte in data[4:]:
        for i in range(8):
            bits.append((byte >> i) & 1)
    if dummy_bits:
        bits = bits[:-dummy_bits]
    if limit is not None:
        bits = bits[:limit]
    return int(sum(bits)), len(bits)


def load_gt(path):
    gt = defaultdict(list)
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            fid = int(parts[0])
            x1, y1 = float(parts[2]), float(parts[3])
            x2, y2 = x1 + float(parts[4]), y1 + float(parts[5])
            gt[fid].append([x1, y1, x2, y2])
    print(f"GT: {len(gt)} frames, {sum(len(v) for v in gt.values())} objects")
    return gt


def iou(a, b):
    xi1, yi1 = max(a[0], b[0]), max(a[1], b[1])
    xi2, yi2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def eval_frame(preds, gts, threshold):
    if not gts and not preds:
        return 0, 0, 0
    if not gts:
        return 0, len(preds), 0
    if not preds:
        return 0, 0, len(gts)

    matched, tp, fp = set(), 0, 0
    for pred in preds:
        best_i, best_v = -1, 0
        for i, gt in enumerate(gts):
            if i in matched:
                continue
            v = iou(pred, gt)
            if v > best_v:
                best_v, best_i = v, i
        if best_v >= threshold:
            tp += 1
            matched.add(best_i)
        else:
            fp += 1
    return tp, fp, len(gts) - len(matched)


def compute_f1(pred_dict, gt, threshold):
    tp = fp = fn = 0
    for fid, preds in pred_dict.items():
        t, f, n = eval_frame(preds, gt.get(fid, []), threshold)
        tp += t
        fp += f
        fn += n
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return f1, precision, recall, tp, fp, fn


def load_raw_rgb_as_bgr_chw(path, width, height):
    data = open(path, "rb").read()
    expected = width * height * 3
    if len(data) != expected:
        raise ValueError(f"Bad raw frame size for {path}: {len(data)} != {expected}")
    arr_rgb = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
    arr_bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
    return arr_bgr.transpose(2, 0, 1)


def yolo_infer_batch(model, imgs_chw, args):
    iw, ih = args.yolo_infer_width, args.yolo_infer_height
    scale_x = args.hr_width / iw
    scale_y = args.hr_height / ih

    imgs_hwc = [
        cv2.resize(img.transpose(1, 2, 0), (iw, ih), interpolation=cv2.INTER_LINEAR)
        if (args.hr_width, args.hr_height) != (iw, ih)
        else img.transpose(1, 2, 0)
        for img in imgs_chw
    ]
    results = model(imgs_hwc, verbose=False, conf=args.conf_threshold)

    vehicle_classes = {int(x) for x in args.vehicle_classes.split(",") if x.strip()}
    all_boxes = []
    for result in results:
        boxes = []
        if result.boxes is not None:
            for box in result.boxes:
                if int(box.cls[0].item()) in vehicle_classes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    boxes.append([x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y])
        all_boxes.append(boxes)
    return all_boxes


def export_nemo_frames(args, dataset_dir, profile_path, sr_frame_dir, output_frame_dir, timing):
    sr_files = get_frames(sr_frame_dir, args.max_frames)
    if len(sr_files) < args.max_frames:
        raise RuntimeError(
            "NEMO offline SR raw frames are missing or incomplete.\n"
            f"Expected at least {args.max_frames} frames in:\n  {sr_frame_dir}\n"
            f"Found: {len(sr_files)}\n\n"
            "Generate them in the NEMO container first. One practical way is to run "
            "NEMO's quality/test or a small export script that calls "
            "libvpx.save_rgb_frame(...) and libvpx.setup_sr_frame(...), then rerun this "
            "engorgio-side evaluator."
        )

    require_file(profile_path, "NEMO cache profile")
    os.makedirs(output_frame_dir, exist_ok=True)
    cmd = [
        args.vpxdec,
        "--codec=vp9",
        "--noblit",
        "--frame-buffers=50",
        f"--dataset-dir={dataset_dir}",
        f"--input-video-name={args.lr_video_name}",
        "--decode-mode=decode_cache",
        "--dnn-mode=offline_dnn",
        "--cache-mode=profile_cache",
        f"--output-width={args.hr_width}",
        f"--output-height={args.hr_height}",
        f"--dnn-name={args.dnn_name}",
        f"--dnn-scale={args.hr_height // args.lr_height}",
        f"--cache-profile-name={args.profile_name}",
        f"--threads={get_num_threads(args.lr_height)}",
        "--save-rgbframe",
        "--save-metadata",
        f"--skip={args.skip}",
        f"--limit={args.max_frames}",
    ]

    print("Running end-to-end export:", " ".join(cmd))
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    timing["decode_cache_export"] = time.perf_counter() - t0


def evaluate_detection(args, frame_dir, gt, yolo_model, timing):
    files = get_frames(frame_dir, args.max_frames)
    if not files:
        raise FileNotFoundError(f"No NEMO raw frames found in {frame_dir}")

    print(f"YOLO input frames: {len(files)} from {frame_dir}")
    pred_dict = {}
    read_prepare_time = 0.0
    yolo_time = 0.0

    for start in range(0, len(files), args.yolo_batch):
        batch_files = files[start:start + args.yolo_batch]
        t0 = time.perf_counter()
        imgs = [load_raw_rgb_as_bgr_chw(path, args.hr_width, args.hr_height) for path in batch_files]
        fids = [int(os.path.basename(path).split(".")[0]) + 1 for path in batch_files]
        read_prepare_time += time.perf_counter() - t0

        cuda_sync()
        t0 = time.perf_counter()
        boxes_list = yolo_infer_batch(yolo_model, imgs, args)
        cuda_sync()
        yolo_time += time.perf_counter() - t0

        for fid, boxes in zip(fids, boxes_list):
            pred_dict[fid] = boxes

    timing["read_prepare_nemo_frames"] = read_prepare_time
    timing["yolo"] = yolo_time

    t0 = time.perf_counter()
    metrics = compute_f1(pred_dict, gt, args.iou_threshold)
    timing["f1_eval"] = time.perf_counter() - t0
    return metrics, len(files)


def main():
    args = parse_args()
    dataset_dir = os.path.join(args.nemo_data_root, args.content)
    profile_path = os.path.join(
        dataset_dir, "profile", args.lr_video_name, args.dnn_name, f"{args.profile_name}.profile"
    )
    sr_frame_dir = os.path.join(dataset_dir, "image", args.lr_video_name, args.dnn_name)
    output_frame_dir = os.path.join(sr_frame_dir, args.profile_name)

    require_dir(dataset_dir, "NEMO dataset directory")
    require_file(args.vpxdec, "vpxdec")
    require_file(profile_path, "NEMO cache profile")
    require_file(args.gt, "ground truth")
    require_file(args.yolo_model, "YOLO model")
    os.makedirs(args.output_dir, exist_ok=True)

    anchor_count, profile_frames = count_profile_anchors(profile_path, args.max_frames)
    print("=" * 64)
    print("NEMO evaluation from engorgio container")
    print("=" * 64)
    print(f"dataset_dir      : {dataset_dir}")
    print(f"profile          : {profile_path}")
    print(f"sr_frame_dir     : {sr_frame_dir}")
    print(f"output_frame_dir : {output_frame_dir}")
    print(f"vpxdec           : {args.vpxdec}")
    print(f"gt               : {args.gt}")
    print(f"yolo_model       : {args.yolo_model}")
    print(f"profile anchors  : {anchor_count}/{profile_frames} ({anchor_count / max(profile_frames, 1):.4f})")

    sr_files = get_frames(sr_frame_dir, args.max_frames)
    nemo_files = get_frames(output_frame_dir, args.max_frames)
    print(f"offline SR frames: {len(sr_files)}")
    print(f"NEMO frames      : {len(nemo_files)}")
    if args.check_only:
        print("check-only complete")
        return

    timing = {}
    gt = load_gt(args.gt)
    export_nemo_frames(args, dataset_dir, profile_path, sr_frame_dir, output_frame_dir, timing)

    print("\nLoading YOLO...")
    with contextlib.redirect_stderr(io.StringIO()):
        yolo_model = YOLO(args.yolo_model, task="detect", verbose=False)

    metrics, n_frames = evaluate_detection(args, output_frame_dir, gt, yolo_model, timing)
    f1, precision, recall, tp, fp, fn = metrics

    total_time = sum(timing.values())
    fps = n_frames / total_time if total_time > 0 else 0.0

    result = {
        "method": "NEMO",
        "content": args.content,
        "lr_video_name": args.lr_video_name,
        "dnn_name": args.dnn_name,
        "profile_name": args.profile_name,
        "n_frames": n_frames,
        "anchor_count": anchor_count,
        "anchor_ratio": anchor_count / max(profile_frames, 1),
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "fps": fps,
        "total_time": total_time,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "timing": timing,
    }

    out_json = os.path.join(args.output_dir, f"nemo_{args.profile_name}_engorgio_eval.json")
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    print("\n" + "=" * 64)
    print(f"NEMO FPS={fps:.2f}  F1={f1:.4f}  P={precision:.4f}  R={recall:.4f}")
    print(f"TP={tp} FP={fp} FN={fn}")
    print("Timing:")
    for key, value in timing.items():
        print(f"  {key:26s}: {value:.3f}s ({value / max(total_time, 1e-9) * 100:.1f}%)")
    print(f"Total time: {total_time:.3f}s")
    print(f"JSON saved: {out_json}")


if __name__ == "__main__":
    main()
