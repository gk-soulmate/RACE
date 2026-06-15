#!/usr/bin/env python3
"""
Multi-stream benchmark for Only-infer, Per-frame SR, Neuro, and NEMO.

The script measures total E2E throughput for stream counts 1/2/3/4 by launching
one process per stream on the same GPU.

Default data layout is the local ReduHance four-camera aligned dataset:
  c001/c002/c003/c004, 640x360 LR input, 1920x1080 GT coordinates.

Default method definitions used here:
  only_infer   : LR frame -> YOLO
  per_frame_sr : LR frame -> EDSR TensorRT every frame -> YOLO
  neuro        : evaluate_neuro.py profile anchor SR timing + vpxdec decode_cache -> YOLO
  nemo         : evaluate_nemo.py profile anchor SR timing + vpxdec decode_cache -> YOLO

Neuro/NEMO always use the vpxdec export path and shared YOLO detection to avoid
loading one YOLO TensorRT context per stream.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import os
import subprocess
import struct
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from multiprocessing import get_context, shared_memory
from multiprocessing.context import SpawnContext
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


STREAM_IDS = ("c001", "c002", "c003", "c004")

METHOD_ALIASES = {
    "only": "only_infer",
    "only-infer": "only_infer",
    "only_infer": "only_infer",
    "infer": "only_infer",
    "perframe": "per_frame_sr",
    "per-frame": "per_frame_sr",
    "per-frame-sr": "per_frame_sr",
    "per_frame": "per_frame_sr",
    "per_frame_sr": "per_frame_sr",
    "sr": "per_frame_sr",
    "neuro": "neuro",
    "nemo": "nemo",
    "all": "all",
}

METHOD_DISPLAY = {
    "only_infer": "Only-infer",
    "per_frame_sr": "Per-frame SR",
    "neuro": "Neuro",
    "nemo": "NEMO",
}

METHODS = ("only_infer", "per_frame_sr", "neuro", "nemo")


@dataclass(frozen=True)
class StreamConfig:
    stream_id: str
    lr_video: str
    gt_path: str


def script_dir() -> Path:
    return Path(__file__).resolve().parent


def repo_root() -> Path:
    here = script_dir()
    for candidate in (here, here.parent):
        if (candidate / "dataset").exists() or (candidate / "temp_model").exists():
            return candidate
    return here.parent if here.name == "evaluators" else here


def first_existing_path(paths: Sequence[str]) -> str:
    for path in paths:
        if path and os.path.exists(path):
            return path
    return paths[0]


def default_manifest_path() -> Optional[str]:
    path = repo_root() / "experiments" / "multistream" / "stream_manifest.json"
    return str(path) if path.is_file() else None


def default_reduhance_root() -> str:
    return first_existing_path([
        "/workspace/research/ReduHance/Proprocessing",
        "/home/xinyan/ReduHance/Proprocessing",
    ])


def default_nemo_code_root() -> str:
    return first_existing_path([
        "/workspace/research/Nemo/nemo",
        "/workspace/Nemo/nemo",
        "/home/xinyan/Nemo/nemo",
    ])


def default_nemo_data_root() -> str:
    return first_existing_path([
        "/workspace/research/Nemo/nemo-data",
        "/workspace/nemo-data",
        "/home/xinyan/Nemo/nemo-data",
    ])


def remap_known_mount_path(path: Optional[str]) -> List[str]:
    if not path:
        return []
    candidates = [path]
    home_prefix = "/home/xinyan/"
    if path.startswith(home_prefix):
        candidates.append("/workspace/research/" + path[len(home_prefix):])
    nemo_prefix = "/workspace/nemo-data"
    if path == nemo_prefix or path.startswith(nemo_prefix + "/"):
        candidates.append("/workspace/research/Nemo/nemo-data" + path[len(nemo_prefix):])
    return candidates


def parse_csv_list(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def normalize_methods(value: str) -> List[str]:
    raw = parse_csv_list(value)
    normalized: List[str] = []
    for item in raw:
        key = METHOD_ALIASES.get(item.lower())
        if key is None:
            raise ValueError(f"Unknown method '{item}'. Valid: {', '.join(METHOD_ALIASES)}")
        if key == "all":
            for method in METHODS:
                if method not in normalized:
                    normalized.append(method)
            continue
        if key not in normalized:
            normalized.append(key)
    return normalized


def parse_stream_counts(value: str) -> List[int]:
    counts = [int(item) for item in parse_csv_list(value)]
    for count in counts:
        if count < 1 or count > 4:
            raise ValueError("--stream-counts values must be in 1..4")
    return counts


def parse_vehicle_classes(value: str) -> List[int]:
    return [int(item) for item in parse_csv_list(value)]


def build_arg_parser() -> argparse.ArgumentParser:
    root = repo_root()
    parser = argparse.ArgumentParser(
        description="Benchmark E2E throughput vs #streams and latency CDF.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--methods", default="all",
                        help="Comma list: only-infer,per-frame-sr,neuro,nemo,all.")
    parser.add_argument("--stream-counts", default="1,2,3,4",
                        help="Comma list of parallel stream counts.")
    parser.add_argument("--stream-ids", default=",".join(STREAM_IDS),
                        help="Ordered stream IDs. Count N uses the first N IDs.")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--manifest", default=default_manifest_path(),
                        help="Optional multistream manifest produced by prepare_host_videos.py.")
    parser.add_argument("--manifest-project", choices=["engorgio", "nemo"], default="engorgio",
                        help="Project dataset layout to read when --manifest is set.")
    parser.add_argument("--lr-video-dir",
                        default=str(root / "dataset" / "multistream"))
    parser.add_argument("--lr-video-template", default="{stream}/video/360p_700kbps_s0_d180.webm")
    parser.add_argument("--gt-dir",
                        default=str(root / "dataset" / "multistream"))
    parser.add_argument("--gt-template", default="{stream}/gt_1080.txt")
    parser.add_argument("--output-dir",
                        default=str(root / "results" / "multistream"))

    parser.add_argument("--yolo-model",
                        default=str(root / "temp_model" / "yolo11n_1920*1088.engine"))
    parser.add_argument("--yolo-fallback-model",
                        default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--allow-multiprocess-trt-yolo", action="store_true",
                        help=argparse.SUPPRESS)
    parser.add_argument("--perframe-edsr-engine",
                        default=str(root / "temp_model" / "EDSR.engine"),
                        help="EDSR engine for Per-frame SR; matches evaluate_bat_1920.py.")
    parser.add_argument("--edsr-engine",
                        default=str(root / "temp_model" / "edsr_B8_F32_S3.engine"))
    parser.add_argument("--edsr-fallback-checkpoint",
                        default=str(root / "result" / "traffic" / "checkpoint" / "360p_700kbps_d180_train.webm" / "EDSR_B8_F32_S3" / "EDSR_B8_F32_S3_e20.pt"),
                        help="PyTorch EDSR checkpoint used if TensorRT deserialization fails.")
    parser.add_argument("--disable-edsr-fallback", action="store_true")

    parser.add_argument("--lr-width", type=int, default=640)
    parser.add_argument("--lr-height", type=int, default=360)
    parser.add_argument("--hr-width", type=int, default=1920)
    parser.add_argument("--hr-height", type=int, default=1080)
    parser.add_argument("--yolo-infer-width", type=int, default=1920)
    parser.add_argument("--yolo-infer-height", type=int, default=1088)
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Total input window per stream. Defaults to warmup_frames + detect_frames.")
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--yolo-batch", type=int, default=8)
    parser.add_argument("--warmup-frames", type=int, default=300,
                        help="Video warmup frames to read but exclude from YOLO/F1/latency.")
    parser.add_argument("--detect-frames", type=int, default=1500,
                        help="Frames after warmup that enter YOLO/F1/latency/throughput.")
    parser.add_argument("--model-warmup-frames", type=int, default=5,
                        help="EDSR/NEMO model warmup iterations.")
    parser.add_argument("--warmup-yolo-batches", type=int, default=2,
                        help="YOLO warmup batches passed to vpxdec E2E evaluators.")
    parser.add_argument("--pace-fps", type=float, default=0.0,
                        help="0 means max-throughput mode. Use 10 for paced latency.")

    parser.add_argument("--conf-threshold", type=float, default=0.5)
    parser.add_argument("--iou-threshold", type=float, default=0.2)
    parser.add_argument("--vehicle-classes", default="1,2,3,5,7")
    parser.add_argument("--no-f1", action="store_true",
                        help="Skip F1 computation; still runs YOLO for throughput.")

    parser.add_argument("--neuro-evaluator", default=str(script_dir() / "evaluate_neuro.py"))
    parser.add_argument("--nemo-evaluator", default=str(script_dir() / "evaluate_nemo.py"))
    parser.add_argument("--neuro-vpxdec", default=None,
                        help="Optional override passed to evaluate_neuro.py --vpxdec.")
    parser.add_argument("--nemo-vpxdec", default=None,
                        help="Optional override passed to evaluate_nemo.py --vpxdec.")
    parser.add_argument("--neuro-profile-name", default=None,
                        help="Override manifest engorgio.profile_name for vpxdec Neuro.")
    parser.add_argument("--nemo-profile-name", default="nemo_0.5",
                        help="Override manifest nemo.profile_name for vpxdec NEMO.")
    parser.set_defaults(vpxdec_raw_mode="rgb")

    parser.add_argument("--nemo-code-root", default=default_nemo_code_root())
    parser.add_argument("--nemo-data-root", default=default_nemo_data_root())
    parser.add_argument("--nemo-content", default="my_video", help=argparse.SUPPRESS)
    parser.add_argument("--nemo-lr-video-name", default="360p_1024kbps_s0_d180.webm", help=argparse.SUPPRESS)
    parser.set_defaults(
        nemo_dnn_name="NEMO_S_B4_F29_S3_deconv",
        nemo_model_type="nemo_s",
        nemo_num_blocks=4,
        nemo_num_filters=29,
        nemo_upsample_type="deconv",
    )

    parser.add_argument("--barrier-timeout", type=float, default=1800.0)
    parser.add_argument("--cdf-points", type=int, default=200)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--skip-unavailable", action="store_true",
                        help="Skip methods whose runtime dependencies are missing.")
    return parser


def ensure_file(path: str, description: str) -> None:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{description} not found: {path}")


def ensure_dir(path: str, description: str) -> None:
    if not os.path.isdir(path):
        raise FileNotFoundError(f"{description} not found: {path}")


def build_stream_configs(args: argparse.Namespace) -> List[StreamConfig]:
    if args.manifest:
        with open(args.manifest) as f:
            manifest = json.load(f)
        project = manifest[args.manifest_project]
        root = project_root_from_manifest(project)
        lr_video_name = project["lr_video_name"]
        configs = []
        for item in manifest["streams"]:
            stream_id = item["id"]
            content = item[f"{args.manifest_project}_content"]
            content_dir = os.path.join(root, content)
            lr_video = os.path.join(content_dir, "video", lr_video_name)
            gt_path = os.path.join(content_dir, "gt_1080.txt")
            ensure_file(lr_video, f"{args.manifest_project} LR video for {stream_id}")
            if not args.no_f1:
                ensure_file(gt_path, f"{args.manifest_project} GT for {stream_id}")
            configs.append(StreamConfig(stream_id=stream_id, lr_video=lr_video, gt_path=gt_path))
        return configs

    stream_ids = parse_csv_list(args.stream_ids)
    configs: List[StreamConfig] = []
    for stream_id in stream_ids:
        lr_video = os.path.join(
            args.lr_video_dir,
            args.lr_video_template.format(stream=stream_id),
        )
        gt_path = os.path.join(
            args.gt_dir,
            args.gt_template.format(stream=stream_id),
        )
        ensure_file(lr_video, f"LR video for {stream_id}")
        if not args.no_f1:
            ensure_file(gt_path, f"GT for {stream_id}")
        configs.append(StreamConfig(stream_id=stream_id, lr_video=lr_video, gt_path=gt_path))
    return configs


def load_manifest(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    if not args.manifest:
        return None
    with open(args.manifest) as f:
        return json.load(f)


def project_root_from_manifest(project: Dict[str, Any]) -> str:
    candidates: List[str] = []
    for key in ("data_root_host", "data_root_container"):
        for candidate in remap_known_mount_path(project.get(key)):
            if candidate not in candidates:
                candidates.append(candidate)
    for root in candidates:
        if os.path.isdir(root):
            return root
    if not candidates:
        raise ValueError("Manifest project is missing data_root_host/data_root_container")
    return candidates[0]


def stream_entry_from_manifest(manifest: Dict[str, Any], stream_id: str) -> Dict[str, Any]:
    for item in manifest["streams"]:
        if item["id"] == stream_id:
            return item
    raise KeyError(f"Stream {stream_id} not found in manifest")


def parse_cache_profile(path: str, max_frames: int) -> List[int]:
    with open(path, "rb") as f:
        data = f.read()

    bits: List[int] = []
    if len(data) >= 5:
        dummy_bits = struct.unpack("=I", data[:4])[0]
        if 0 <= dummy_bits < 8:
            for byte in data[4:]:
                for bit_idx in range(8):
                    bits.append((byte >> bit_idx) & 1)
            if dummy_bits:
                bits = bits[:-dummy_bits]

    if len(bits) < max_frames and len(data) >= max_frames:
        bits = [1 if byte else 0 for byte in data[:max_frames]]

    bits = bits[:max_frames]
    if len(bits) < max_frames:
        bits.extend([0] * (max_frames - len(bits)))
    return bits


def profile_path_for_stream(
    method: str,
    stream_cfg: StreamConfig,
    manifest: Dict[str, Any],
    args: argparse.Namespace,
) -> str:
    stream_entry = stream_entry_from_manifest(manifest, stream_cfg.stream_id)

    if method == "neuro":
        project = manifest["engorgio"]
        root = project_root_from_manifest(project)
        content = stream_entry["engorgio_content"]
        data_dir = os.path.join(root, content)
        lr_video_name = project["lr_video_name"]
        profile_name = args.neuro_profile_name or project["profile_name"]
        candidates = [
            os.path.join(data_dir, "profile", lr_video_name, f"{profile_name}.profile"),
            os.path.join(data_dir, "profile", lr_video_name, project["dnn_name"], f"{profile_name}.profile"),
        ]
    elif method == "nemo":
        project = manifest["nemo"]
        root = first_existing_path(
            remap_known_mount_path(args.nemo_data_root) + [project_root_from_manifest(project)]
        )
        content = stream_entry["nemo_content"]
        data_dir = os.path.join(root, content)
        lr_video_name = project["lr_video_name"]
        profile_name = args.nemo_profile_name or project["profile_name"]
        candidates = [
            os.path.join(data_dir, "profile", lr_video_name, project["dnn_name"], f"{profile_name}.profile"),
        ]
    else:
        raise ValueError(f"Unsupported profile method: {method}")

    for path in candidates:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"{METHOD_DISPLAY[method]} profile not found; checked: {candidates}")


def vpxdec_evaluator_output(method: str, output_dir: str, profile_name: str) -> str:
    if method == "neuro":
        return os.path.join(output_dir, "results_neuro_e2e.json")
    if method == "nemo":
        return os.path.join(output_dir, f"nemo_{profile_name}_engorgio_eval.json")
    raise ValueError(f"Unsupported vpxdec method: {method}")


def build_vpxdec_eval_command(
    method: str,
    stream_cfg: StreamConfig,
    manifest: Dict[str, Any],
    args: argparse.Namespace,
    output_dir: str,
) -> Tuple[List[str], str]:
    stream_entry = stream_entry_from_manifest(manifest, stream_cfg.stream_id)

    common = [
        "--gt", stream_cfg.gt_path,
        "--yolo-model", args.yolo_model,
        "--output-dir", output_dir,
        "--lr-width", str(args.lr_width),
        "--lr-height", str(args.lr_height),
        "--hr-width", str(args.hr_width),
        "--hr-height", str(args.hr_height),
        "--yolo-infer-width", str(args.yolo_infer_width),
        "--yolo-infer-height", str(args.yolo_infer_height),
        "--max-frames", str(args.max_frames),
        "--skip", str(args.skip),
        "--iou-threshold", str(args.iou_threshold),
        "--conf-threshold", str(args.conf_threshold),
        "--yolo-batch", str(args.yolo_batch),
        "--warmup-yolo-batches", str(args.warmup_yolo_batches),
        "--vehicle-classes", args.vehicle_classes,
    ]

    if method == "neuro":
        project = manifest["engorgio"]
        root = project_root_from_manifest(project)
        content = stream_entry["engorgio_content"]
        data_dir = os.path.join(root, content)
        lr_video_name = project["lr_video_name"]
        dnn_name = project["dnn_name"]
        profile_name = args.neuro_profile_name or project["profile_name"]
        lr_video_path = os.path.join(data_dir, "video", lr_video_name)
        lr_raw_dir = os.path.join(data_dir, "image", lr_video_name)
        selective_dir = os.path.join(lr_raw_dir, dnn_name, profile_name)
        profile_path = os.path.join(
            data_dir, "profile", lr_video_name, f"{profile_name}.profile"
        )
        command = [
            sys.executable,
            args.neuro_evaluator,
            "--base", str(repo_root()),
            "--data", data_dir,
            "--lr-raw-dir", lr_raw_dir,
            "--lr-video", lr_video_path,
            "--selective-dir", selective_dir,
            "--profile", profile_path,
            "--edsr-engine", args.edsr_engine,
            "--export-only",
        ] + common
        if args.neuro_vpxdec:
            command += ["--vpxdec", args.neuro_vpxdec]
        return command, profile_name

    project = manifest["nemo"]
    root = first_existing_path(
        remap_known_mount_path(args.nemo_data_root) + [project_root_from_manifest(project)]
    )
    profile_name = args.nemo_profile_name or project["profile_name"]
    command = [
        sys.executable,
        args.nemo_evaluator,
        "--nemo-code-root", args.nemo_code_root,
        "--nemo-data-root", root,
        "--content", stream_entry["nemo_content"],
        "--lr-video-name", project["lr_video_name"],
        "--dnn-name", project["dnn_name"],
        "--profile-name", profile_name,
        "--edsr-engine", args.edsr_engine,
        "--export-only",
    ] + common
    if args.nemo_vpxdec:
        command += ["--vpxdec", args.nemo_vpxdec]
    return command, profile_name


def vpxdec_output_frame_dir(
    method: str,
    stream_cfg: StreamConfig,
    manifest: Dict[str, Any],
    args: argparse.Namespace,
    profile_name: str,
) -> str:
    stream_entry = stream_entry_from_manifest(manifest, stream_cfg.stream_id)
    if method == "neuro":
        project = manifest["engorgio"]
        root = project_root_from_manifest(project)
        data_dir = os.path.join(root, stream_entry["engorgio_content"])
        return os.path.join(
            data_dir,
            "image",
            project["lr_video_name"],
            project["dnn_name"],
            profile_name,
        )

    project = manifest["nemo"]
    root = first_existing_path(
        remap_known_mount_path(args.nemo_data_root) + [project_root_from_manifest(project)]
    )
    data_dir = os.path.join(root, stream_entry["nemo_content"])
    return os.path.join(
        data_dir,
        "image",
        project["lr_video_name"],
        project["dnn_name"],
        profile_name,
    )


def read_log_tail(path: str, max_chars: int = 4000) -> str:
    try:
        with open(path, "r", errors="replace") as f:
            text = f.read()
    except OSError:
        return ""
    return text[-max_chars:]


def cuda_sync() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def open_video(path: str, skip: int) -> Any:
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    if skip:
        cap.set(cv2.CAP_PROP_POS_FRAMES, skip)
    return cap


def load_gt(path: str) -> Dict[int, List[List[float]]]:
    gt: Dict[int, List[List[float]]] = defaultdict(list)
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            fid = int(parts[0])
            x1 = float(parts[2])
            y1 = float(parts[3])
            x2 = x1 + float(parts[4])
            y2 = y1 + float(parts[5])
            gt[fid].append([x1, y1, x2, y2])
    return gt


def iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    xi1 = max(box_a[0], box_b[0])
    yi1 = max(box_a[1], box_b[1])
    xi2 = min(box_a[2], box_b[2])
    yi2 = min(box_a[3], box_b[3])
    inter = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def eval_frame(
    preds: Sequence[Sequence[float]],
    gts: Sequence[Sequence[float]],
    threshold: float,
) -> Tuple[int, int, int]:
    if not preds and not gts:
        return 0, 0, 0
    if not preds:
        return 0, 0, len(gts)
    if not gts:
        return 0, len(preds), 0

    matched = set()
    tp = 0
    fp = 0
    for pred in preds:
        best_idx = -1
        best_iou = 0.0
        for idx, gt in enumerate(gts):
            if idx in matched:
                continue
            value = iou(pred, gt)
            if value > best_iou:
                best_iou = value
                best_idx = idx
        if best_iou >= threshold:
            tp += 1
            matched.add(best_idx)
        else:
            fp += 1
    return tp, fp, len(gts) - len(matched)


def compute_f1(
    pred_dict: Dict[int, List[List[float]]],
    gt: Dict[int, List[List[float]]],
    threshold: float,
) -> Dict[str, Any]:
    tp = fp = fn = 0
    frame_ids = sorted(set(gt.keys()) | set(pred_dict.keys()))
    for fid in frame_ids:
        t, f, n = eval_frame(pred_dict.get(fid, []), gt.get(fid, []), threshold)
        tp += t
        fp += f
        fn += n
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def configure_frame_window(args: argparse.Namespace) -> None:
    if args.warmup_frames < 0:
        raise ValueError("--warmup-frames must be >= 0")
    if args.detect_frames < 1:
        raise ValueError("--detect-frames must be >= 1")
    if args.max_frames is None:
        args.max_frames = args.warmup_frames + args.detect_frames
    if args.max_frames < 1:
        raise ValueError("--max-frames must be >= 1")
    if args.max_frames < args.warmup_frames + args.detect_frames:
        raise ValueError("--max-frames must be >= --warmup-frames + --detect-frames")

    args.first_detect_frame = args.skip + args.warmup_frames + 1
    args.last_detect_frame = args.skip + args.warmup_frames + args.detect_frames


def is_detection_frame(args: argparse.Namespace, frame_id: int) -> bool:
    return int(args.first_detect_frame) <= int(frame_id) <= int(args.last_detect_frame)


def filter_gt_for_detection(
    gt: Dict[int, List[List[float]]],
    args: argparse.Namespace,
) -> Dict[int, List[List[float]]]:
    return {fid: boxes for fid, boxes in gt.items() if is_detection_frame(args, fid)}


def window_metadata(
    args: argparse.Namespace,
    input_frames: int,
    timing_includes_warmup: bool,
) -> Dict[str, Any]:
    return {
        "input_frames": int(input_frames),
        "warmup_frames": int(args.warmup_frames),
        "detect_frames": int(args.detect_frames),
        "first_detect_frame": int(args.first_detect_frame),
        "last_detect_frame": int(args.last_detect_frame),
        "timing_includes_warmup": bool(timing_includes_warmup),
    }


def percentile(values: Sequence[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct / 100.0
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def write_latency_record(
    fh: Any,
    method: str,
    stream_count: int,
    repeat: int,
    stream_id: str,
    frame_id: int,
    global_start_ns: int,
    frame_start_ns: int,
    done_ns: int,
) -> float:
    latency_ms = (done_ns - frame_start_ns) / 1e6
    record = {
        "method": METHOD_DISPLAY[method],
        "method_key": method,
        "streams": stream_count,
        "repeat": repeat,
        "stream": stream_id,
        "frame": frame_id,
        "start_ms": (frame_start_ns - global_start_ns) / 1e6,
        "done_ms": (done_ns - global_start_ns) / 1e6,
        "latency_ms": latency_ms,
    }
    fh.write(json.dumps(record, separators=(",", ":")) + "\n")
    return latency_ms


def load_yolo_model(model_path: str, args: argparse.Namespace) -> Any:
    os.environ["YOLO_VERBOSE"] = "False"
    import numpy as np
    from ultralytics import YOLO

    with contextlib.redirect_stderr(io.StringIO()):
        model = YOLO(model_path, task="detect", verbose=False)
    dummy = np.zeros((args.yolo_infer_height, args.yolo_infer_width, 3), dtype=np.uint8)
    try:
        model([dummy for _ in range(max(1, args.yolo_batch))], verbose=False, conf=args.conf_threshold)
    except Exception as exc:
        raise RuntimeError(
            f"YOLO engine failed at batch={args.yolo_batch}. "
            "Rebuild the TensorRT engine with this batch size or pass a supported --yolo-batch."
        ) from exc
    cuda_sync()
    return model


def warmup_yolo(model: Any, args: argparse.Namespace) -> None:
    import numpy as np

    if args.warmup_yolo_batches <= 0:
        return
    batch = max(1, args.yolo_batch)
    dummy = [
        np.zeros((args.yolo_infer_height, args.yolo_infer_width, 3), dtype=np.uint8)
        for _ in range(batch)
    ]
    for _ in range(args.warmup_yolo_batches):
        model(dummy, verbose=False, conf=args.conf_threshold)
    cuda_sync()


def yolo_infer_batch(
    model: Any,
    imgs_hwc: Sequence[Any],
    args: argparse.Namespace,
) -> List[List[List[float]]]:
    import cv2

    infer_w = args.yolo_infer_width
    infer_h = args.yolo_infer_height
    scale_x = args.hr_width / infer_w
    scale_y = args.hr_height / infer_h

    resized = []
    for img in imgs_hwc:
        if img.shape[1] != infer_w or img.shape[0] != infer_h:
            resized.append(cv2.resize(img, (infer_w, infer_h), interpolation=cv2.INTER_LINEAR))
        else:
            resized.append(img)

    results = model(resized, verbose=False, conf=args.conf_threshold)
    vehicle_classes = set(args.vehicle_classes_list)
    all_boxes: List[List[List[float]]] = []
    for result in results:
        boxes: List[List[float]] = []
        if result.boxes is not None:
            for box in result.boxes:
                cls = int(box.cls[0].item())
                if cls not in vehicle_classes:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                boxes.append([x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y])
        all_boxes.append(boxes)
    return all_boxes


def yolo_infer_batch_hwc_native(
    model: Any,
    imgs_hwc: Sequence[Any],
    args: argparse.Namespace,
    coord_w: int,
    coord_h: int,
) -> List[List[List[float]]]:
    """Match evaluate_bat_1920.py Only-infer: HWC frames go to YOLO as-is."""
    results = model(imgs_hwc, verbose=False, conf=args.conf_threshold)
    vehicle_classes = set(args.vehicle_classes_list)
    all_boxes: List[List[List[float]]] = []
    for img, result in zip(imgs_hwc, results):
        height, width = img.shape[:2]
        scale_x = coord_w / width
        scale_y = coord_h / height
        boxes: List[List[float]] = []
        if result.boxes is not None:
            for box in result.boxes:
                cls = int(box.cls[0].item())
                if cls not in vehicle_classes:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                boxes.append([x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y])
        all_boxes.append(boxes)
    return all_boxes


def reuse_or_upscale_latest_anchor(frame_bgr: Any, latest_anchor_bgr: Optional[Any], args: argparse.Namespace) -> Any:
    if latest_anchor_bgr is not None:
        return latest_anchor_bgr

    import cv2

    return cv2.resize(
        frame_bgr,
        (args.hr_width, args.hr_height),
        interpolation=cv2.INTER_LINEAR,
    )


def yolo_infer_batch_chw(
    model: Any,
    imgs_chw: Sequence[Any],
    args: argparse.Namespace,
    src_w: int,
    src_h: int,
) -> List[List[List[float]]]:
    import cv2

    infer_w = args.yolo_infer_width
    infer_h = args.yolo_infer_height
    scale_x = src_w / infer_w
    scale_y = src_h / infer_h

    if src_w != infer_w or src_h != infer_h:
        imgs_hwc = [
            cv2.resize(img.transpose(1, 2, 0), (infer_w, infer_h), interpolation=cv2.INTER_LINEAR)
            for img in imgs_chw
        ]
    else:
        imgs_hwc = [img.transpose(1, 2, 0) for img in imgs_chw]

    results = model(imgs_hwc, verbose=False, conf=args.conf_threshold)
    vehicle_classes = set(args.vehicle_classes_list)
    all_boxes: List[List[List[float]]] = []
    for result in results:
        boxes: List[List[float]] = []
        if result.boxes is not None:
            for box in result.boxes:
                cls = int(box.cls[0].item())
                if cls not in vehicle_classes:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                boxes.append([x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y])
        all_boxes.append(boxes)
    return all_boxes


def get_raw_frames(frame_dir: str, max_frames: int) -> List[str]:
    files = sorted(Path(frame_dir).glob("*.raw"))
    return [str(path) for path in files if "_" not in path.stem][:max_frames]


def ensure_raw_frames_are_not_black(files: Sequence[str], label: str) -> None:
    import numpy as np

    sample_indices = {0, 1, 2, len(files) // 4, len(files) // 2, (len(files) * 3) // 4, len(files) - 1}
    for idx in sorted(i for i in sample_indices if 0 <= i < len(files)):
        path = files[idx]
        data = np.fromfile(path, dtype=np.uint8)
        if data.size and np.count_nonzero(data):
            return
    raise RuntimeError(
        f"{label} raw frames look all-zero. Regenerate the WebM/raw artifacts "
        "with the updated prepare_host_videos.py and prepare_*_container.py --force."
    )


def load_raw_as_bgr_chw(path: str, width: int, height: int, mode: str) -> Any:
    import cv2
    import numpy as np

    data = open(path, "rb").read()
    expected = width * height * 3
    if len(data) != expected:
        raise ValueError(f"Bad raw frame size for {path}: {len(data)} != {expected}")
    if mode == "rgb":
        arr_rgb = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
        arr_bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
    elif mode == "bgr":
        arr_bgr = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
    elif mode == "rgb-planar":
        arr_rgb = np.frombuffer(data, dtype=np.uint8).reshape(3, height, width).transpose(1, 2, 0)
        arr_bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
    elif mode == "bgr-planar":
        arr_bgr = np.frombuffer(data, dtype=np.uint8).reshape(3, height, width).transpose(1, 2, 0)
    else:
        raise ValueError(f"Unknown raw mode: {mode}")
    return arr_bgr.transpose(2, 0, 1)


def load_edsr_engine(engine_path: str, args: argparse.Namespace) -> Any:
    import numpy as np
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.ERROR)
    with open(engine_path, "rb") as f:
        engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError(f"Failed to deserialize EDSR engine: {engine_path}")

    ctx = engine.create_execution_context()
    in_name = out_name = None
    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        mode = engine.get_tensor_mode(name)
        if mode == trt.TensorIOMode.INPUT:
            in_name = name
        else:
            out_name = name
    if in_name is None or out_name is None:
        raise RuntimeError("Could not find EDSR input/output tensor names")

    ctx.set_input_shape(in_name, (1, 3, args.lr_height, args.lr_width))
    d_in = torch.empty(
        1, 3, args.lr_height, args.lr_width, dtype=torch.float32, device="cuda"
    )
    d_out = torch.empty(
        1, 3, args.hr_height, args.hr_width, dtype=torch.float32, device="cuda"
    )
    ctx.set_tensor_address(in_name, d_in.data_ptr())
    ctx.set_tensor_address(out_name, d_out.data_ptr())
    stream = torch.cuda.current_stream()

    def infer_single(img_rgb_chw_uint8: Any) -> Any:
        src = torch.from_numpy(img_rgb_chw_uint8.copy()).float().unsqueeze(0).cuda()
        d_in.copy_(src)
        ctx.execute_async_v3(stream_handle=stream.cuda_stream)
        torch.cuda.synchronize()
        return d_out.squeeze(0).clamp(0, 255).byte().cpu().numpy()

    infer_single._refs = (engine, ctx, d_in, d_out, np)  # keep alive
    return infer_single


def load_edsr_pytorch(checkpoint_path: str, args: argparse.Namespace) -> Any:
    import numpy as np
    import torch

    dnn_root = str(repo_root() / "data" / "dnn")
    if dnn_root not in sys.path:
        sys.path.insert(0, dnn_root)
    from model.edsr import EDSR

    class ModelArgs:
        pass

    model_args = ModelArgs()
    model_args.num_blocks = 8
    model_args.num_channels = 32
    model_args.scale = args.hr_height // args.lr_height
    model = EDSR(model_args).cuda().eval()

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state = checkpoint["state_dict"]
        elif "model" in checkpoint and isinstance(checkpoint["model"], dict):
            state = checkpoint["model"]
        else:
            state = checkpoint
    else:
        state = checkpoint

    cleaned = {}
    for key, value in state.items():
        cleaned[key[7:] if key.startswith("module.") else key] = value
    model.load_state_dict(cleaned, strict=False)

    def infer_single(img_rgb_chw_uint8: Any) -> Any:
        with torch.no_grad():
            tensor = torch.from_numpy(img_rgb_chw_uint8.copy()).float().unsqueeze(0).cuda()
            out = model(tensor).squeeze(0).clamp(0, 255).byte().cpu().numpy()
        return out

    infer_single._refs = (model, np)
    return infer_single


def load_edsr(args: argparse.Namespace) -> Any:
    try:
        return load_edsr_engine(args.edsr_engine, args)
    except Exception:
        if args.disable_edsr_fallback:
            raise
        fallback = getattr(args, "edsr_fallback_checkpoint", None)
        if fallback and os.path.isfile(fallback):
            print(
                f"[warn] EDSR TensorRT failed for {args.edsr_engine}; "
                f"falling back to PyTorch checkpoint {fallback}",
                file=sys.stderr,
                flush=True,
            )
            return load_edsr_pytorch(fallback, args)
        raise


def edsr_args_for_method(method: str, args: argparse.Namespace) -> argparse.Namespace:
    if method != "per_frame_sr":
        return args
    copied = argparse.Namespace(**vars(args))
    copied.edsr_engine = args.perframe_edsr_engine
    copied.disable_edsr_fallback = True
    return copied


def warmup_edsr(edsr_fn: Any, args: argparse.Namespace) -> None:
    import numpy as np

    dummy = np.zeros((3, args.lr_height, args.lr_width), dtype=np.uint8)
    for _ in range(max(0, args.model_warmup_frames)):
        edsr_fn(dummy)
    cuda_sync()


def load_nemo_model(args: argparse.Namespace) -> Tuple[Any, Any]:
    code_root = args.nemo_code_root
    if code_root not in sys.path:
        sys.path.insert(0, code_root)

    import tensorflow.compat.v1 as tf

    tf.disable_v2_behavior()
    if not tf.executing_eagerly():
        tf.enable_eager_execution()
    try:
        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        pass

    from nemo.dnn.utility import build_model

    scale = args.hr_height // args.lr_height
    model = build_model(
        args.nemo_model_type,
        args.nemo_num_blocks,
        args.nemo_num_filters,
        scale,
        args.nemo_upsample_type,
    )
    if model.name != args.nemo_dnn_name:
        raise ValueError(f"NEMO model name {model.name} != {args.nemo_dnn_name}")

    checkpoint_dir = os.path.join(
        args.nemo_data_root,
        args.nemo_content,
        "checkpoint",
        args.nemo_lr_video_name,
        model.name,
    )
    ckpt_path = tf.train.latest_checkpoint(checkpoint_dir)
    if ckpt_path is None:
        raise FileNotFoundError(f"No NEMO checkpoint found in {checkpoint_dir}")
    ckpt = tf.train.Checkpoint(model=model)
    ckpt.restore(ckpt_path).expect_partial()
    return model, tf


def warmup_nemo(model: Any, tf: Any, args: argparse.Namespace) -> None:
    dummy = tf.zeros((1, args.lr_height, args.lr_width, 3), dtype=tf.float32)
    for _ in range(max(0, args.model_warmup_frames)):
        _ = model(dummy)
    cuda_sync()


def nemo_infer_frame(model: Any, tf: Any, frame_bgr: Any) -> Any:
    import cv2
    import numpy as np

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    tensor = tf.convert_to_tensor(rgb[None, ...], dtype=tf.float32)
    output = model(tensor)
    if hasattr(output, "numpy"):
        out_np = output.numpy()
    else:
        out_np = tf.keras.backend.get_value(output)
    sr_rgb = np.clip(out_np[0], 0, 255).astype(np.uint8)
    return cv2.cvtColor(sr_rgb, cv2.COLOR_RGB2BGR)


def anchor_stride(anchor_ratio: float) -> int:
    if anchor_ratio <= 0:
        return 10**9
    return max(1, int(round(1.0 / anchor_ratio)))


def scheduled_frame_start_ns(
    global_start_ns: int,
    frame_index_zero_based: int,
    pace_fps: float,
) -> int:
    if pace_fps <= 0:
        return time.perf_counter_ns()
    release_ns = global_start_ns + int(frame_index_zero_based * 1_000_000_000 / pace_fps)
    now = time.perf_counter_ns()
    if now < release_ns:
        time.sleep((release_ns - now) / 1e9)
    return release_ns


def method_batch_size(method: str, args: argparse.Namespace) -> int:
    return args.yolo_batch


def gop_frame_count(args: argparse.Namespace, manifest: Optional[Dict[str, Any]]) -> int:
    if manifest is not None:
        fps = int(manifest.get("fps", 10) or 10)
        if fps > 0:
            return fps
    return 10


def release_gpu_memory() -> None:
    try:
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


def _video_gop_worker_main(
    stream_id: str,
    video_path: str,
    gop_frames: int,
    task_queue: Any,
    result_queue: Any,
    shm_name: str,
    shm_shape: Tuple[int, int, int, int, int],
    dtype_name: str,
) -> None:
    import cv2
    import numpy as np

    shm = None
    cap = None
    try:
        shm = shared_memory.SharedMemory(name=shm_name)
        frame_array = np.ndarray(shm_shape, dtype=np.dtype(dtype_name), buffer=shm.buf)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video for {stream_id}: {video_path}")

        frame_h = int(shm_shape[2])
        frame_w = int(shm_shape[3])
        while True:
            task = task_queue.get()
            if task.get("kind") == "close":
                break
            if task.get("kind") != "read_gop":
                raise RuntimeError(f"Unexpected task for {stream_id}: {task}")

            job_id = str(task["job_id"])
            slot = int(task["slot"])
            start_fid = int(task["start_fid"])
            max_frame_id = task.get("max_frame_id")
            if max_frame_id is not None:
                max_frame_id = int(max_frame_id)

            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, start_fid - 1))
            frame_ids: List[int] = []
            t0 = time.perf_counter()
            for offset in range(gop_frames):
                fid = start_fid + offset
                if max_frame_id is not None and fid > max_frame_id:
                    break
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                if frame_bgr.shape[0] != frame_h or frame_bgr.shape[1] != frame_w:
                    frame_bgr = cv2.resize(frame_bgr, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)
                frame_array[slot, offset] = frame_bgr
                frame_ids.append(fid)

            result_queue.put({
                "kind": "prepared",
                "job_id": job_id,
                "slot": slot,
                "stream_id": stream_id,
                "frame_ids": frame_ids,
                "decode_seconds": time.perf_counter() - t0,
            })
    except BaseException:
        result_queue.put({
            "kind": "error",
            "stream_id": stream_id,
            "message": traceback.format_exc(),
        })
    finally:
        if cap is not None:
            cap.release()
        if shm is not None:
            shm.close()


class SharedVideoGOPPool:
    NUM_SLOTS = 2

    def __init__(self, stream_configs: Sequence[StreamConfig], gop_frames: int):
        import cv2
        import numpy as np

        self.stream_configs = list(stream_configs)
        self.gop_frames = int(gop_frames)
        self._ctx = get_context("spawn")
        self._task_queues: Dict[str, Any] = {}
        self._result_queues: Dict[str, Any] = {}
        self._processes: Dict[str, Any] = {}
        self._frame_shms: Dict[str, shared_memory.SharedMemory] = {}
        self._frame_shapes: Dict[str, Tuple[int, int, int, int, int]] = {}
        self._frame_arrays: Dict[str, Any] = {}
        self._submit_count = 0
        dtype = np.dtype(np.uint8)

        try:
            for cfg in self.stream_configs:
                probe = cv2.VideoCapture(cfg.lr_video)
                if not probe.isOpened():
                    raise RuntimeError(f"Could not open video for {cfg.stream_id}: {cfg.lr_video}")
                frame_w = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
                frame_h = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360
                probe.release()

                shape = (self.NUM_SLOTS, self.gop_frames, frame_h, frame_w, 3)
                shm = shared_memory.SharedMemory(create=True, size=int(math.prod(shape)) * dtype.itemsize)
                self._frame_shms[cfg.stream_id] = shm
                self._frame_shapes[cfg.stream_id] = shape
                self._frame_arrays[cfg.stream_id] = np.ndarray(shape, dtype=dtype, buffer=shm.buf)

                task_queue = self._ctx.Queue(maxsize=2)
                result_queue = self._ctx.Queue(maxsize=2)
                process = self._ctx.Process(
                    target=_video_gop_worker_main,
                    args=(cfg.stream_id, cfg.lr_video, self.gop_frames, task_queue, result_queue, shm.name, shape, dtype.name),
                    daemon=True,
                )
                process.start()
                self._task_queues[cfg.stream_id] = task_queue
                self._result_queues[cfg.stream_id] = result_queue
                self._processes[cfg.stream_id] = process
        except Exception:
            self.close()
            raise

    def submit(self, gop_index: int, start_fid: int, max_frame_id: int) -> Dict[str, Any]:
        slot = self._submit_count % self.NUM_SLOTS
        self._submit_count += 1
        job_id = f"g{int(gop_index):06d}_f{int(start_fid):06d}"
        task = {
            "kind": "read_gop",
            "job_id": job_id,
            "slot": slot,
            "start_fid": int(start_fid),
            "max_frame_id": int(max_frame_id),
        }
        for cfg in self.stream_configs:
            self._task_queues[cfg.stream_id].put(task)
        return {
            "job_id": job_id,
            "slot": slot,
            "gop_index": int(gop_index),
            "start_fid": int(start_fid),
            "submitted_ns": time.perf_counter_ns(),
        }

    def collect(self, job: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        results: Dict[str, Dict[str, Any]] = {}
        for cfg in self.stream_configs:
            payload = self._result_queues[cfg.stream_id].get()
            if payload.get("kind") == "error":
                raise RuntimeError(payload.get("message", f"Worker failed for {cfg.stream_id}"))
            if payload.get("kind") != "prepared" or payload.get("job_id") != job["job_id"]:
                raise RuntimeError(f"Mismatched GOP result for {cfg.stream_id}: {payload}")
            results[cfg.stream_id] = payload
        return results

    def frame_block(self, stream_id: str, slot: int, count: int) -> Any:
        return self._frame_arrays[stream_id][int(slot), :int(count)]

    def close(self) -> None:
        for queue_obj in self._task_queues.values():
            try:
                queue_obj.put({"kind": "close"})
            except Exception:
                pass
        for process in self._processes.values():
            process.join(timeout=2.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
        for shm in self._frame_shms.values():
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
            except Exception:
                pass
        self._task_queues.clear()
        self._result_queues.clear()
        self._processes.clear()
        self._frame_shms.clear()
        self._frame_arrays.clear()


def default_vpxdec_path(method: str, args: argparse.Namespace) -> str:
    root = repo_root()
    if method == "neuro":
        return args.neuro_vpxdec or first_existing_path([
            str(root / "third_party" / "libvpx-nemo" / "bin" / "vpxdec_nemo_ver2_timing"),
            "/home/xinyan/engorgio/third_party/libvpx-nemo/bin/vpxdec_nemo_ver2_timing",
            str(root / "third_party" / "libvpx-nemo" / "bin" / "vpxdec_nemo_ver2"),
            "/home/xinyan/engorgio/third_party/libvpx-nemo/bin/vpxdec_nemo_ver2",
        ])

    nemo_code_root = first_existing_path(remap_known_mount_path(args.nemo_code_root) + [args.nemo_code_root])
    return args.nemo_vpxdec or first_existing_path([
        os.path.join(nemo_code_root, "third_party", "libvpx", "bin", "vpxdec_nemo_ver2_timing_x86"),
        os.path.join(nemo_code_root, "third_party", "libvpx", "bin", "vpxdec_nemo_ver2_x86"),
        "/home/xinyan/Nemo/nemo/third_party/libvpx/bin/vpxdec_nemo_ver2_timing_x86",
        "/home/xinyan/Nemo/nemo/third_party/libvpx/bin/vpxdec_nemo_ver2_x86",
    ])


def vpxdec_stream_spec(
    method: str,
    stream_cfg: StreamConfig,
    manifest: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, str]:
    stream_entry = stream_entry_from_manifest(manifest, stream_cfg.stream_id)
    if method == "neuro":
        project = manifest["engorgio"]
        root = project_root_from_manifest(project)
        content = stream_entry["engorgio_content"]
        data_dir = os.path.join(root, content)
        profile_name = args.neuro_profile_name or project["profile_name"]
        lr_video_name = project["lr_video_name"]
        dnn_name = project["dnn_name"]
    elif method == "nemo":
        project = manifest["nemo"]
        root = first_existing_path(remap_known_mount_path(args.nemo_data_root) + [project_root_from_manifest(project)])
        content = stream_entry["nemo_content"]
        data_dir = os.path.join(root, content)
        profile_name = args.nemo_profile_name or project["profile_name"]
        lr_video_name = project["lr_video_name"]
        dnn_name = project["dnn_name"]
    else:
        raise ValueError(f"Unsupported vpxdec method: {method}")

    profile_path = profile_path_for_stream(method, stream_cfg, manifest, args)
    return {
        "data_dir": data_dir,
        "lr_video_name": lr_video_name,
        "lr_video_path": os.path.join(data_dir, "video", lr_video_name),
        "dnn_name": dnn_name,
        "profile_name": profile_name,
        "profile_path": profile_path,
        "vpxdec": default_vpxdec_path(method, args),
    }


def build_vpxdec_stream_command(spec: Dict[str, str], args: argparse.Namespace, write_fd: int) -> List[str]:
    return [
        spec["vpxdec"],
        "--codec=vp9",
        "--noblit",
        "--frame-buffers=50",
        f"--dataset-dir={spec['data_dir']}",
        f"--input-video-name={spec['lr_video_name']}",
        "--decode-mode=decode_cache",
        "--dnn-mode=offline_dnn",
        "--cache-mode=profile_cache",
        f"--output-width={args.hr_width}",
        f"--output-height={args.hr_height}",
        f"--dnn-name={spec['dnn_name']}",
        f"--dnn-scale={args.hr_height // args.lr_height}",
        f"--cache-profile-name={spec['profile_name']}",
        "--threads=1",
        f"--pipe-rgbframe-fd={write_fd}",
        "--save-metadata",
        "--save-latency",
        f"--skip={args.skip}",
        f"--limit={args.max_frames}",
    ]


def read_exact(stream: Any, size: int) -> Optional[bytes]:
    chunks: List[bytes] = []
    remaining = int(size)
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            if chunks:
                raise EOFError("vpxdec pipe ended in the middle of a frame")
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class VpxdecPipeStream:
    def __init__(
        self,
        method: str,
        stream_cfg: StreamConfig,
        spec: Dict[str, str],
        args: argparse.Namespace,
        log_path: str,
    ):
        self.method = method
        self.stream_cfg = stream_cfg
        self.spec = spec
        self.args = args
        self.log_path = log_path
        self.frame_bytes = int(args.hr_width * args.hr_height * 3)
        self.proc: Optional[subprocess.Popen[Any]] = None
        self.read_fd: Optional[int] = None
        self.write_fd: Optional[int] = None
        self.pipe_fh: Optional[Any] = None
        self.next_fid = int(args.skip) + 1
        self.log_fh: Optional[Any] = None
        self.eof = False

    def start(self) -> None:
        ensure_file(self.spec["vpxdec"], f"{METHOD_DISPLAY[self.method]} vpxdec")
        ensure_file(self.spec["profile_path"], f"{METHOD_DISPLAY[self.method]} profile for {self.stream_cfg.stream_id}")
        ensure_file(self.spec["lr_video_path"], f"{METHOD_DISPLAY[self.method]} LR video for {self.stream_cfg.stream_id}")
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

        read_fd, write_fd = os.pipe()
        self.read_fd = read_fd
        self.write_fd = write_fd
        cmd = build_vpxdec_stream_command(self.spec, self.args, write_fd)
        self.log_fh = open(self.log_path, "w")
        print(
            f"[launch] {METHOD_DISPLAY[self.method]} stream={self.stream_cfg.stream_id}: {' '.join(cmd)}",
            flush=True,
        )
        self.proc = subprocess.Popen(cmd, stdout=self.log_fh, stderr=subprocess.STDOUT, pass_fds=(write_fd,))
        os.close(write_fd)
        self.write_fd = None
        self.pipe_fh = os.fdopen(read_fd, "rb", buffering=0)
        self.read_fd = None

    def read_gop(self, gop_frames: int) -> List[Tuple[int, Any, int]]:
        import cv2
        import numpy as np

        frames: List[Tuple[int, Any, int]] = []
        if self.eof:
            return frames
        if self.pipe_fh is None:
            raise RuntimeError(
                f"{METHOD_DISPLAY[self.method]} stream has not been started: {self.stream_cfg.stream_id}"
            )
        for _ in range(int(gop_frames)):
            data = read_exact(self.pipe_fh, self.frame_bytes)
            if data is None:
                self.eof = True
                break
            fid = self.next_fid
            self.next_fid += 1
            ready_ns = time.perf_counter_ns()
            arr_rgb = np.frombuffer(data, dtype=np.uint8).reshape(self.args.hr_height, self.args.hr_width, 3)
            arr_bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
            frames.append((int(fid), arr_bgr.transpose(2, 0, 1), int(ready_ns)))
        return frames

    def close(self) -> None:
        if self.write_fd is not None:
            try:
                os.close(self.write_fd)
            except OSError:
                pass
            self.write_fd = None
        if self.read_fd is not None:
            try:
                os.close(self.read_fd)
            except OSError:
                pass
            self.read_fd = None
        if self.pipe_fh is not None:
            try:
                self.pipe_fh.close()
            except OSError:
                pass
            self.pipe_fh = None
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self.log_fh is not None:
            self.log_fh.close()
            self.log_fh = None

    def check_returncode(self) -> None:
        if self.proc is None:
            return
        ret = self.proc.wait()
        if self.log_fh is not None:
            self.log_fh.close()
            self.log_fh = None
        if ret != 0:
            raise RuntimeError(
                f"{METHOD_DISPLAY[self.method]} vpxdec failed for {self.stream_cfg.stream_id} "
                f"with exit code {ret}. Log: {self.log_path}\n{read_log_tail(self.log_path)}"
            )


def time_profile_selected_sr(
    method: str,
    stream_configs: Sequence[StreamConfig],
    manifest: Dict[str, Any],
    args: argparse.Namespace,
) -> Tuple[Dict[str, float], Dict[str, int]]:
    import cv2

    timing = {"read_profile": 0.0, "read_lr_frames": 0.0, "selective_sr": 0.0}
    specs = {cfg.stream_id: vpxdec_stream_spec(method, cfg, manifest, args) for cfg in stream_configs}
    frame_limit = args.skip + args.max_frames
    anchor_bits_by_stream: Dict[str, List[int]] = {}
    anchor_counts = {cfg.stream_id: 0 for cfg in stream_configs}

    for cfg in stream_configs:
        t0 = time.perf_counter()
        bits = parse_cache_profile(specs[cfg.stream_id]["profile_path"], frame_limit)
        timing["read_profile"] += time.perf_counter() - t0
        anchor_bits_by_stream[cfg.stream_id] = bits[args.skip:frame_limit]

    print(f"[load] shared EDSR TensorRT for {METHOD_DISPLAY[method]} anchor SR timing", flush=True)
    sr_args = argparse.Namespace(**vars(args))
    sr_args.disable_edsr_fallback = True
    edsr_fn = load_edsr(sr_args)
    warmup_edsr(edsr_fn, sr_args)

    caps = {cfg.stream_id: open_video(specs[cfg.stream_id]["lr_video_path"], args.skip) for cfg in stream_configs}
    try:
        for frame_index in range(args.max_frames):
            fid = args.skip + frame_index + 1
            any_frame = False
            for cfg in stream_configs:
                stream_id = cfg.stream_id
                t0 = time.perf_counter()
                ok, frame_bgr = caps[stream_id].read()
                read_elapsed = time.perf_counter() - t0
                if not ok:
                    continue
                any_frame = True
                if not is_detection_frame(args, fid):
                    continue
                timing["read_lr_frames"] += read_elapsed
                bits = anchor_bits_by_stream[stream_id]
                if frame_index >= len(bits) or not bits[frame_index]:
                    continue
                img_rgb_chw = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
                cuda_sync()
                t0 = time.perf_counter()
                _ = edsr_fn(img_rgb_chw)
                cuda_sync()
                timing["selective_sr"] += time.perf_counter() - t0
                anchor_counts[stream_id] += 1
            if not any_frame:
                break
    finally:
        for cap in caps.values():
            cap.release()
        edsr_fn = None
        release_gpu_memory()

    return timing, anchor_counts


def run_one_video_gop_group(
    method: str,
    stream_configs: Sequence[StreamConfig],
    stream_count: int,
    repeat: int,
    args: argparse.Namespace,
    run_dir: str,
    manifest: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    import cv2

    selected = list(stream_configs[:stream_count])
    gop_frames = gop_frame_count(args, manifest)
    group_name = f"{method}_s{stream_count}_r{repeat}"
    latency_dir = os.path.join(run_dir, "latency", group_name)
    os.makedirs(latency_dir, exist_ok=True)

    latency_files = {
        cfg.stream_id: open(os.path.join(latency_dir, f"{cfg.stream_id}.jsonl"), "w")
        for cfg in selected
    }
    gt = {
        cfg.stream_id: None if args.no_f1 else filter_gt_for_detection(load_gt(cfg.gt_path), args)
        for cfg in selected
    }
    pred_dicts: Dict[str, Dict[int, List[List[float]]]] = {cfg.stream_id: {} for cfg in selected}
    latencies: Dict[str, List[float]] = {cfg.stream_id: [] for cfg in selected}
    frame_counts = {cfg.stream_id: 0 for cfg in selected}
    input_counts = {cfg.stream_id: 0 for cfg in selected}
    anchor_counts = {cfg.stream_id: 0 for cfg in selected}
    timing = {"collect_gop": 0.0, "edsr": 0.0, "yolo": 0.0, "f1_eval": 0.0}

    print(f"[load] shared YOLO TensorRT for {METHOD_DISPLAY[method]} batch={args.yolo_batch}", flush=True)
    yolo_model = load_yolo_model(args.yolo_model, args)
    warmup_yolo(yolo_model, args)

    edsr_fn = None
    if method == "per_frame_sr":
        print(f"[load] shared EDSR TensorRT for {METHOD_DISPLAY[method]}", flush=True)
        edsr_args = edsr_args_for_method(method, args)
        edsr_fn = load_edsr(edsr_args)
        warmup_edsr(edsr_fn, edsr_args)

    batch_imgs: List[Any] = []
    batch_meta: List[Tuple[str, int, int]] = []
    pipeline_start_ns = time.perf_counter_ns()
    start_ns: Optional[int] = None
    max_frame_id = args.skip + args.max_frames
    pool = SharedVideoGOPPool(selected, gop_frames)

    def flush_batch() -> None:
        nonlocal batch_imgs, batch_meta
        if not batch_imgs:
            return
        cuda_sync()
        t0 = time.perf_counter()
        if method == "only_infer":
            boxes_list = yolo_infer_batch_hwc_native(yolo_model, batch_imgs, args, args.hr_width, args.hr_height)
        else:
            boxes_list = yolo_infer_batch(yolo_model, batch_imgs, args)
        cuda_sync()
        timing["yolo"] += time.perf_counter() - t0
        done_ns = time.perf_counter_ns()
        record_start_ns = start_ns if start_ns is not None else min(item[2] for item in batch_meta)
        for (stream_id, fid, frame_start_ns), boxes in zip(batch_meta, boxes_list):
            latency = write_latency_record(
                latency_files[stream_id], method, stream_count, repeat, stream_id, fid,
                record_start_ns, frame_start_ns, done_ns,
            )
            latencies[stream_id].append(latency)
            if not args.no_f1:
                pred_dicts[stream_id][fid] = boxes
        batch_imgs = []
        batch_meta = []

    try:
        current_job: Optional[Dict[str, Any]] = pool.submit(0, args.skip + 1, max_frame_id)
        while current_job is not None:
            t0 = time.perf_counter()
            payloads = pool.collect(current_job)
            collect_elapsed = time.perf_counter() - t0
            total_gop_frames = sum(len(payload["frame_ids"]) for payload in payloads.values())
            if any(
                is_detection_frame(args, int(fid))
                for payload in payloads.values()
                for fid in payload["frame_ids"]
            ):
                timing["collect_gop"] += collect_elapsed
            if total_gop_frames == 0:
                break

            next_start = int(current_job["start_fid"]) + gop_frames
            next_job = None
            if next_start <= max_frame_id:
                next_job = pool.submit(int(current_job["gop_index"]) + 1, next_start, max_frame_id)

            for cfg in selected:
                payload = payloads[cfg.stream_id]
                fids = payload["frame_ids"]
                if not fids:
                    continue
                block = pool.frame_block(cfg.stream_id, int(payload["slot"]), len(fids))
                for offset, fid in enumerate(fids):
                    frame_bgr = block[offset]
                    input_counts[cfg.stream_id] += 1
                    if not is_detection_frame(args, int(fid)):
                        continue
                    frame_start_ns = int(current_job["submitted_ns"])
                    if start_ns is None:
                        start_ns = frame_start_ns
                    if method == "only_infer":
                        yolo_img = frame_bgr
                    elif method == "per_frame_sr":
                        assert edsr_fn is not None
                        img_rgb_chw = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
                        cuda_sync()
                        t0 = time.perf_counter()
                        sr_rgb_chw = edsr_fn(img_rgb_chw)
                        cuda_sync()
                        timing["edsr"] += time.perf_counter() - t0
                        yolo_img = sr_rgb_chw[::-1, :, :].transpose(1, 2, 0).copy()
                    else:
                        raise ValueError(f"Unsupported video GOP method: {method}")

                    frame_counts[cfg.stream_id] += 1
                    batch_imgs.append(yolo_img)
                    batch_meta.append((cfg.stream_id, int(fid), frame_start_ns))
                    if len(batch_imgs) >= args.yolo_batch:
                        flush_batch()
            current_job = next_job
        flush_batch()
    finally:
        pool.close()
        for fh in latency_files.values():
            fh.close()

    end_ns = time.perf_counter_ns()
    result_start_ns = start_ns if start_ns is not None else pipeline_start_ns
    results: List[Dict[str, Any]] = []
    for cfg in selected:
        metrics = {"f1": None, "precision": None, "recall": None, "tp": None, "fp": None, "fn": None}
        if not args.no_f1 and gt[cfg.stream_id] is not None:
            t0 = time.perf_counter()
            metrics = compute_f1(pred_dicts[cfg.stream_id], gt[cfg.stream_id], args.iou_threshold)
            timing["f1_eval"] += time.perf_counter() - t0
        results.append({
            "event": "done",
            "method": method,
            "method_display": METHOD_DISPLAY[method],
            "stream": cfg.stream_id,
            "streams": stream_count,
            "repeat": repeat,
            "frames": frame_counts[cfg.stream_id],
            "anchors": anchor_counts[cfg.stream_id],
            "start_ns": result_start_ns,
            "end_ns": end_ns,
            "elapsed_s": (end_ns - result_start_ns) / 1e9,
            "latency_file": os.path.join(latency_dir, f"{cfg.stream_id}.jsonl"),
            "latency_count": len(latencies[cfg.stream_id]),
            "latency_p50_ms": percentile(latencies[cfg.stream_id], 50),
            "latency_p95_ms": percentile(latencies[cfg.stream_id], 95),
            "latency_p99_ms": percentile(latencies[cfg.stream_id], 99),
            "timing": dict(timing),
            "timing_semantics": "race_gop_video: warmup frames are read but excluded from YOLO/F1/latency; elapsed_s covers the detection window after model warmup.",
            **window_metadata(args, input_counts[cfg.stream_id], timing_includes_warmup=False),
            **metrics,
        })
        print(
            f"[done] {METHOD_DISPLAY[method]} streams={stream_count} repeat={repeat} "
            f"stream={cfg.stream_id} frames={frame_counts[cfg.stream_id]}",
            flush=True,
        )
    yolo_model = None
    edsr_fn = None
    release_gpu_memory()
    return results


def run_one_vpxdec_stream_gop_group(
    method: str,
    stream_configs: Sequence[StreamConfig],
    stream_count: int,
    repeat: int,
    args: argparse.Namespace,
    run_dir: str,
    manifest: Dict[str, Any],
) -> List[Dict[str, Any]]:
    selected = list(stream_configs[:stream_count])
    gop_frames = gop_frame_count(args, manifest)
    group_name = f"{method}_s{stream_count}_r{repeat}"
    latency_dir = os.path.join(run_dir, "latency", group_name)
    log_dir = os.path.join(run_dir, "vpxdec_stream", group_name)
    os.makedirs(latency_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    latency_files = {
        cfg.stream_id: open(os.path.join(latency_dir, f"{cfg.stream_id}.jsonl"), "w")
        for cfg in selected
    }
    gt = {cfg.stream_id: filter_gt_for_detection(load_gt(cfg.gt_path), args) for cfg in selected}
    pred_dicts: Dict[str, Dict[int, List[List[float]]]] = {cfg.stream_id: {} for cfg in selected}
    latencies: Dict[str, List[float]] = {cfg.stream_id: [] for cfg in selected}
    frame_counts = {cfg.stream_id: 0 for cfg in selected}
    input_counts = {cfg.stream_id: 0 for cfg in selected}
    specs = {cfg.stream_id: vpxdec_stream_spec(method, cfg, manifest, args) for cfg in selected}

    logical_start_ns: Optional[int] = None
    sr_timing, anchor_counts = time_profile_selected_sr(method, selected, manifest, args)

    print(f"[load] shared YOLO TensorRT for {METHOD_DISPLAY[method]} batch={args.yolo_batch}", flush=True)
    yolo_model = load_yolo_model(args.yolo_model, args)
    warmup_yolo(yolo_model, args)

    streams = [
        VpxdecPipeStream(
            method,
            cfg,
            specs[cfg.stream_id],
            args,
            os.path.join(log_dir, f"{cfg.stream_id}.log"),
        )
        for cfg in selected
    ]
    batch_imgs: List[Any] = []
    batch_meta: List[Tuple[str, int, int]] = []
    yolo_time = 0.0
    stream_started: Optional[float] = None

    def flush_batch() -> None:
        nonlocal batch_imgs, batch_meta, yolo_time
        if not batch_imgs:
            return
        cuda_sync()
        t0 = time.perf_counter()
        boxes_list = yolo_infer_batch_chw(yolo_model, batch_imgs, args, args.hr_width, args.hr_height)
        cuda_sync()
        yolo_time += time.perf_counter() - t0
        done_ns = time.perf_counter_ns()
        record_start_ns = logical_start_ns if logical_start_ns is not None else min(item[2] for item in batch_meta)
        for (stream_id, fid, frame_start_ns), boxes in zip(batch_meta, boxes_list):
            latency = write_latency_record(
                latency_files[stream_id], method, stream_count, repeat, stream_id, fid,
                record_start_ns, frame_start_ns, done_ns,
            )
            latencies[stream_id].append(latency)
            pred_dicts[stream_id][fid] = boxes
        batch_imgs = []
        batch_meta = []

    try:
        for stream in streams:
            stream.start()
        while True:
            active_next_fids = [stream.next_fid for stream in streams if not stream.eof]
            if active_next_fids:
                gop_first_fid = min(active_next_fids)
                gop_last_fid = gop_first_fid + gop_frames - 1
                if (
                    stream_started is None
                    and gop_last_fid >= args.first_detect_frame
                    and gop_first_fid <= args.last_detect_frame
                ):
                    stream_started = time.perf_counter()
                    logical_start_ns = time.perf_counter_ns()
            total_gop_frames = 0
            gop_items: List[Tuple[str, int, Any, int]] = []
            for stream in streams:
                frames = stream.read_gop(gop_frames)
                total_gop_frames += len(frames)
                for fid, img_chw, ready_ns in frames:
                    gop_items.append((stream.stream_cfg.stream_id, fid, img_chw, ready_ns))
            if total_gop_frames == 0:
                break

            for stream_id, fid, img_chw, ready_ns in gop_items:
                input_counts[stream_id] += 1
                if not is_detection_frame(args, fid):
                    continue
                if logical_start_ns is None:
                    logical_start_ns = ready_ns
                if stream_started is None:
                    stream_started = time.perf_counter()
                frame_counts[stream_id] += 1
                batch_imgs.append(img_chw)
                batch_meta.append((stream_id, fid, ready_ns))
                if len(batch_imgs) >= args.yolo_batch:
                    flush_batch()
        flush_batch()
        for stream in streams:
            stream.check_returncode()
    finally:
        for stream in streams:
            stream.close()
        for fh in latency_files.values():
            fh.close()

    if logical_start_ns is None:
        logical_start_ns = time.perf_counter_ns()
    stream_wall = time.perf_counter() - stream_started if stream_started is not None else 0.0
    timing = dict(sr_timing)
    timing["decode_cache_stream"] = max(0.0, stream_wall - yolo_time)
    timing["yolo"] = yolo_time
    timing["f1_eval"] = 0.0

    results: List[Dict[str, Any]] = []
    for cfg in selected:
        t0 = time.perf_counter()
        metrics = compute_f1(pred_dicts[cfg.stream_id], gt[cfg.stream_id], args.iou_threshold)
        timing["f1_eval"] += time.perf_counter() - t0
        total_time_s = sum(timing.values())
        end_ns = logical_start_ns + int(total_time_s * 1_000_000_000)
        results.append({
            "event": "done",
            "method": method,
            "method_display": METHOD_DISPLAY[method],
            "stream": cfg.stream_id,
            "streams": stream_count,
            "repeat": repeat,
            "frames": frame_counts[cfg.stream_id],
            "anchors": anchor_counts[cfg.stream_id],
            "start_ns": logical_start_ns,
            "end_ns": end_ns,
            "elapsed_s": total_time_s,
            "launcher_wall_time_s": (time.perf_counter_ns() - logical_start_ns) / 1e9,
            "log_file": os.path.join(log_dir, f"{cfg.stream_id}.log"),
            "latency_file": os.path.join(latency_dir, f"{cfg.stream_id}.jsonl"),
            "latency_count": len(latencies[cfg.stream_id]),
            "latency_p50_ms": percentile(latencies[cfg.stream_id], 50),
            "latency_p95_ms": percentile(latencies[cfg.stream_id], 95),
            "latency_p99_ms": percentile(latencies[cfg.stream_id], 99),
            "timing": dict(timing),
            "timing_semantics": "race_gop_vpxdec_pipe_serial: vpxdec pipe frames are read synchronously by the main thread; warmup frames are consumed to preserve cache/profile state but excluded from YOLO/F1/latency and elapsed_s. total_time=sum(read_profile, read_lr_frames, selective_sr, decode_cache_stream, yolo, f1_eval) for the detection window.",
            **window_metadata(args, input_counts[cfg.stream_id], timing_includes_warmup=False),
            **metrics,
        })
        print(
            f"[done] {METHOD_DISPLAY[method]} streams={stream_count} repeat={repeat} "
            f"stream={cfg.stream_id} frames={frame_counts[cfg.stream_id]}",
            flush=True,
        )
    yolo_model = None
    release_gpu_memory()
    return results


def run_one_race_gop_group(
    method: str,
    stream_configs: Sequence[StreamConfig],
    stream_count: int,
    repeat: int,
    args: argparse.Namespace,
    run_dir: str,
    manifest: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if method in {"only_infer", "per_frame_sr"}:
        return run_one_video_gop_group(method, stream_configs, stream_count, repeat, args, run_dir, manifest)
    if manifest is None:
        raise RuntimeError("Neuro/NEMO GOP benchmark requires --manifest")
    return run_one_vpxdec_stream_gop_group(method, stream_configs, stream_count, repeat, args, run_dir, manifest)


def process_stream(
    method: str,
    stream_cfg: StreamConfig,
    stream_count: int,
    repeat: int,
    args: argparse.Namespace,
    global_start_ns: int,
    latency_path: str,
) -> Dict[str, Any]:
    import cv2

    cap = open_video(stream_cfg.lr_video, args.skip)
    yolo_model = load_yolo_model(args.yolo_model, args)
    warmup_yolo(yolo_model, args)

    edsr_fn = None
    nemo_model = None
    nemo_tf = None
    if method in {"per_frame_sr", "neuro"}:
        edsr_args = edsr_args_for_method(method, args)
        edsr_fn = load_edsr(edsr_args)
        warmup_edsr(edsr_fn, edsr_args)
    if method == "nemo":
        nemo_model, nemo_tf = load_nemo_model(args)
        warmup_nemo(nemo_model, nemo_tf, args)

    gt = None
    pred_dict: Dict[int, List[List[float]]] = {}
    if not args.no_f1:
        gt = filter_gt_for_detection(load_gt(stream_cfg.gt_path), args)

    frame_count = 0
    anchor_count = 0
    latencies: List[float] = []
    batch_imgs: List[Any] = []
    batch_frame_ids: List[int] = []
    batch_start_ns: List[int] = []
    batch_size = method_batch_size(method, args)
    stride = anchor_stride(args.anchor_ratio)

    def flush_batch() -> None:
        nonlocal batch_imgs, batch_frame_ids, batch_start_ns
        if not batch_imgs:
            return
        cuda_sync()
        if method == "only_infer":
            boxes_list = yolo_infer_batch_hwc_native(
                yolo_model, batch_imgs, args, args.hr_width, args.hr_height
            )
        else:
            boxes_list = yolo_infer_batch(yolo_model, batch_imgs, args)
        cuda_sync()
        done_ns = time.perf_counter_ns()
        for fid, start_ns, boxes in zip(batch_frame_ids, batch_start_ns, boxes_list):
            latency = write_latency_record(
                latency_fh,
                method,
                stream_count,
                repeat,
                stream_cfg.stream_id,
                fid,
                global_start_ns,
                start_ns,
                done_ns,
            )
            latencies.append(latency)
            if not args.no_f1:
                pred_dict[fid] = boxes
        batch_imgs = []
        batch_frame_ids = []
        batch_start_ns = []

    with open(latency_path, "w") as latency_fh:
        while frame_count < args.max_frames:
            frame_start_ns = scheduled_frame_start_ns(
                global_start_ns, frame_count, args.pace_fps
            )
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_id = args.skip + frame_count + 1
            frame_count += 1

            if method == "only_infer":
                yolo_img = frame_bgr
            elif method == "per_frame_sr":
                assert edsr_fn is not None
                img_rgb_chw = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
                sr_rgb_chw = edsr_fn(img_rgb_chw)
                yolo_img = sr_rgb_chw[::-1, :, :].transpose(1, 2, 0).copy()
            elif method == "neuro":
                assert edsr_fn is not None
                if (frame_id - 1) % stride == 0:
                    anchor_count += 1
                    img_rgb_chw = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
                    sr_rgb_chw = edsr_fn(img_rgb_chw)
                    yolo_img = sr_rgb_chw[::-1, :, :].transpose(1, 2, 0).copy()
                else:
                    yolo_img = frame_bgr
            elif method == "nemo":
                if (frame_id - 1) % stride == 0:
                    anchor_count += 1
                    assert nemo_model is not None and nemo_tf is not None
                    yolo_img = nemo_infer_frame(nemo_model, nemo_tf, frame_bgr)
                else:
                    yolo_img = frame_bgr
            else:
                raise ValueError(f"Unknown method: {method}")

            batch_imgs.append(yolo_img)
            batch_frame_ids.append(frame_id)
            batch_start_ns.append(frame_start_ns)
            if len(batch_imgs) >= batch_size:
                flush_batch()

        flush_batch()
    cap.release()

    end_ns = time.perf_counter_ns()
    metrics = {
        "f1": None,
        "precision": None,
        "recall": None,
        "tp": None,
        "fp": None,
        "fn": None,
    }
    if not args.no_f1 and gt is not None:
        metrics = compute_f1(pred_dict, gt, args.iou_threshold)

    return {
        "event": "done",
        "method": method,
        "method_display": METHOD_DISPLAY[method],
        "stream": stream_cfg.stream_id,
        "streams": stream_count,
        "repeat": repeat,
        "frames": frame_count,
        "anchors": anchor_count,
        "start_ns": global_start_ns,
        "end_ns": end_ns,
        "elapsed_s": (end_ns - global_start_ns) / 1e9,
        "latency_file": latency_path,
        "latency_count": len(latencies),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "latency_p99_ms": percentile(latencies, 99),
        **metrics,
    }


def run_one_shared_group(
    method: str,
    stream_configs: Sequence[StreamConfig],
    stream_count: int,
    repeat: int,
    args: argparse.Namespace,
    run_dir: str,
    manifest: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    import cv2

    if method not in {"only_infer", "per_frame_sr"}:
        raise ValueError("Neuro/NEMO must use the vpxdec benchmark path.")

    selected = list(stream_configs[:stream_count])
    group_name = f"{method}_s{stream_count}_r{repeat}"
    latency_dir = os.path.join(run_dir, "latency", group_name)
    os.makedirs(latency_dir, exist_ok=True)

    caps = {cfg.stream_id: open_video(cfg.lr_video, args.skip) for cfg in selected}
    latency_files = {
        cfg.stream_id: open(os.path.join(latency_dir, f"{cfg.stream_id}.jsonl"), "w")
        for cfg in selected
    }
    gt = {
        cfg.stream_id: None if args.no_f1 else filter_gt_for_detection(load_gt(cfg.gt_path), args)
        for cfg in selected
    }
    pred_dicts: Dict[str, Dict[int, List[List[float]]]] = {
        cfg.stream_id: {} for cfg in selected
    }
    latencies: Dict[str, List[float]] = {cfg.stream_id: [] for cfg in selected}
    frame_counts = {cfg.stream_id: 0 for cfg in selected}
    anchor_counts = {cfg.stream_id: 0 for cfg in selected}

    print(f"[load] shared YOLO TensorRT for {METHOD_DISPLAY[method]}", flush=True)
    yolo_model = load_yolo_model(args.yolo_model, args)
    warmup_yolo(yolo_model, args)

    edsr_fn = None
    if method == "per_frame_sr":
        print(f"[load] shared EDSR TensorRT for {METHOD_DISPLAY[method]}", flush=True)
        edsr_args = edsr_args_for_method(method, args)
        edsr_fn = load_edsr(edsr_args)
        warmup_edsr(edsr_fn, edsr_args)

    batch_imgs: List[Any] = []
    batch_meta: List[Tuple[str, int, int]] = []
    batch_size = method_batch_size(method, args)
    start_ns = time.perf_counter_ns()

    def flush_batch() -> None:
        nonlocal batch_imgs, batch_meta
        if not batch_imgs:
            return
        cuda_sync()
        if method == "only_infer":
            boxes_list = yolo_infer_batch_hwc_native(
                yolo_model, batch_imgs, args, args.hr_width, args.hr_height
            )
        else:
            boxes_list = yolo_infer_batch(yolo_model, batch_imgs, args)
        cuda_sync()
        done_ns = time.perf_counter_ns()
        for (stream_id, fid, frame_start_ns), boxes in zip(batch_meta, boxes_list):
            latency = write_latency_record(
                latency_files[stream_id],
                method,
                stream_count,
                repeat,
                stream_id,
                fid,
                start_ns,
                frame_start_ns,
                done_ns,
            )
            latencies[stream_id].append(latency)
            if not args.no_f1:
                pred_dicts[stream_id][fid] = boxes
        batch_imgs = []
        batch_meta = []

    try:
        for frame_index in range(args.max_frames):
            any_frame = False
            for cfg in selected:
                stream_id = cfg.stream_id
                frame_start_ns = scheduled_frame_start_ns(start_ns, frame_index, args.pace_fps)
                ok, frame_bgr = caps[stream_id].read()
                if not ok:
                    continue
                any_frame = True
                fid = args.skip + frame_counts[stream_id] + 1
                frame_counts[stream_id] += 1

                if method == "only_infer":
                    yolo_img = frame_bgr
                elif method == "per_frame_sr":
                    assert edsr_fn is not None
                    img_rgb_chw = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
                    sr_rgb_chw = edsr_fn(img_rgb_chw)
                    yolo_img = sr_rgb_chw[::-1, :, :].transpose(1, 2, 0).copy()
                else:
                    raise ValueError(f"Unknown method: {method}")

                batch_imgs.append(yolo_img)
                batch_meta.append((stream_id, fid, frame_start_ns))
                if len(batch_imgs) >= batch_size:
                    flush_batch()
            if not any_frame:
                break
        flush_batch()
    finally:
        for cap in caps.values():
            cap.release()
        for fh in latency_files.values():
            fh.close()

    end_ns = time.perf_counter_ns()
    results: List[Dict[str, Any]] = []
    for cfg in selected:
        stream_id = cfg.stream_id
        metrics = {
            "f1": None,
            "precision": None,
            "recall": None,
            "tp": None,
            "fp": None,
            "fn": None,
        }
        if not args.no_f1 and gt[stream_id] is not None:
            metrics = compute_f1(pred_dicts[stream_id], gt[stream_id], args.iou_threshold)
        results.append({
            "event": "done",
            "method": method,
            "method_display": METHOD_DISPLAY[method],
            "stream": stream_id,
            "streams": stream_count,
            "repeat": repeat,
            "frames": frame_counts[stream_id],
            "anchors": anchor_counts[stream_id],
            "start_ns": start_ns,
            "end_ns": end_ns,
            "elapsed_s": (end_ns - start_ns) / 1e9,
            "latency_file": os.path.join(latency_dir, f"{stream_id}.jsonl"),
            "latency_count": len(latencies[stream_id]),
            "latency_p50_ms": percentile(latencies[stream_id], 50),
            "latency_p95_ms": percentile(latencies[stream_id], 95),
            "latency_p99_ms": percentile(latencies[stream_id], 99),
            **metrics,
        })
        print(
            f"[done] {METHOD_DISPLAY[method]} streams={stream_count} repeat={repeat} "
            f"stream={stream_id} frames={frame_counts[stream_id]}",
            flush=True,
        )
    return results


def worker_entry(
    method: str,
    stream_cfg_dict: Dict[str, str],
    stream_count: int,
    repeat: int,
    args_dict: Dict[str, Any],
    barrier: Any,
    start_ns_value: Any,
    latency_path: str,
    queue: Any,
) -> None:
    stream_cfg = StreamConfig(**stream_cfg_dict)
    args = argparse.Namespace(**args_dict)
    try:
        queue.put({
            "event": "ready",
            "method": method,
            "stream": stream_cfg.stream_id,
            "streams": stream_count,
            "repeat": repeat,
        })
        barrier.wait(timeout=args.barrier_timeout)
        global_start_ns = int(start_ns_value.value)
        result = process_stream(
            method,
            stream_cfg,
            stream_count,
            repeat,
            args,
            global_start_ns,
            latency_path,
        )
        queue.put(result)
    except Exception:
        queue.put({
            "event": "error",
            "method": method,
            "stream": stream_cfg.stream_id,
            "streams": stream_count,
            "repeat": repeat,
            "traceback": traceback.format_exc(),
        })
        raise


def args_to_worker_dict(args: argparse.Namespace) -> Dict[str, Any]:
    data = vars(args).copy()
    data["vehicle_classes_list"] = parse_vehicle_classes(args.vehicle_classes)
    return data


def terminate_processes(processes: Sequence[Any]) -> None:
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=5)


def run_one_group(
    ctx: SpawnContext,
    method: str,
    stream_configs: Sequence[StreamConfig],
    stream_count: int,
    repeat: int,
    args: argparse.Namespace,
    run_dir: str,
) -> List[Dict[str, Any]]:
    selected = list(stream_configs[:stream_count])
    group_name = f"{method}_s{stream_count}_r{repeat}"
    latency_dir = os.path.join(run_dir, "latency", group_name)
    os.makedirs(latency_dir, exist_ok=True)

    barrier = ctx.Barrier(stream_count + 1)
    start_ns_value = ctx.Value("q", 0)
    queue = ctx.Queue()
    processes = []
    args_dict = args_to_worker_dict(args)

    for stream_cfg in selected:
        latency_path = os.path.join(latency_dir, f"{stream_cfg.stream_id}.jsonl")
        process = ctx.Process(
            target=worker_entry,
            args=(
                method,
                stream_cfg.__dict__,
                stream_count,
                repeat,
                args_dict,
                barrier,
                start_ns_value,
                latency_path,
                queue,
            ),
            name=f"{group_name}_{stream_cfg.stream_id}",
        )
        process.start()
        processes.append(process)

    ready = 0
    while ready < stream_count:
        message = queue.get()
        if message.get("event") == "ready":
            ready += 1
            print(
                f"[ready] {METHOD_DISPLAY[method]} streams={stream_count} "
                f"repeat={repeat} stream={message['stream']}",
                flush=True,
            )
        elif message.get("event") == "error":
            terminate_processes(processes)
            raise RuntimeError(message["traceback"])

    start_ns_value.value = time.perf_counter_ns()
    barrier.wait(timeout=args.barrier_timeout)

    results: List[Dict[str, Any]] = []
    while len(results) < stream_count:
        message = queue.get()
        if message.get("event") == "done":
            results.append(message)
            print(
                f"[done] {METHOD_DISPLAY[method]} streams={stream_count} "
                f"repeat={repeat} stream={message['stream']} "
                f"frames={message['frames']} elapsed={message['elapsed_s']:.3f}s",
                flush=True,
            )
        elif message.get("event") == "error":
            terminate_processes(processes)
            raise RuntimeError(message["traceback"])

    for process in processes:
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(f"Worker {process.name} exited with {process.exitcode}")
    return results


def choose_vpxdec_raw_mode(
    yolo_model: Any,
    files_by_stream: Dict[str, List[str]],
    args: argparse.Namespace,
) -> str:
    if args.vpxdec_raw_mode != "auto":
        return args.vpxdec_raw_mode

    sample_files: List[str] = []
    for files in files_by_stream.values():
        sample_files.extend(files[:2])
        if len(sample_files) >= 8:
            break
    sample_files = sample_files[:8]
    if not sample_files:
        return "rgb"

    candidates = ["rgb", "bgr", "rgb-planar", "bgr-planar"]
    best_mode = "rgb"
    best_score = -1
    for mode in candidates:
        try:
            imgs = [
                load_raw_as_bgr_chw(path, args.hr_width, args.hr_height, mode)
                for path in sample_files
            ]
            boxes_list = yolo_infer_batch_chw(
                yolo_model,
                imgs,
                args,
                args.hr_width,
                args.hr_height,
            )
            score = sum(len(boxes) for boxes in boxes_list)
        except Exception:
            score = -1
        if score > best_score:
            best_score = score
            best_mode = mode
    return best_mode


def detect_vpxdec_group_outputs(
    method: str,
    stream_items: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, float]]:
    print(f"[load] shared YOLO TensorRT for {METHOD_DISPLAY[method]} detection", flush=True)
    yolo_model = load_yolo_model(args.yolo_model, args)
    warmup_yolo(yolo_model, args)

    pred_dicts: Dict[str, Dict[int, List[List[float]]]] = {
        item["stream"].stream_id: {} for item in stream_items
    }
    files_by_stream = {
        item["stream"].stream_id: get_raw_frames(item["frame_dir"], args.max_frames)
        for item in stream_items
    }
    for item in stream_items:
        stream_id = item["stream"].stream_id
        files = files_by_stream[stream_id]
        if not files:
            raise FileNotFoundError(f"No vpxdec output raw frames for {stream_id}: {item['frame_dir']}")
        ensure_raw_frames_are_not_black(files, f"{METHOD_DISPLAY[method]} {stream_id} vpxdec output")

    gt_by_stream = {
        item["stream"].stream_id: filter_gt_for_detection(load_gt(item["stream"].gt_path), args)
        for item in stream_items
    }
    timing = {
        "read_prepare_vpxdec_frames": 0.0,
        "yolo": 0.0,
        "f1_eval": 0.0,
    }
    batch_imgs: List[Any] = []
    batch_meta: List[Tuple[str, int]] = []
    raw_mode = choose_vpxdec_raw_mode(yolo_model, files_by_stream, args)
    print(f"[detect] vpxdec raw mode: {raw_mode}", flush=True)

    def flush_batch() -> None:
        nonlocal batch_imgs, batch_meta
        if not batch_imgs:
            return
        cuda_sync()
        t0 = time.perf_counter()
        boxes_list = yolo_infer_batch_chw(
            yolo_model,
            batch_imgs,
            args,
            args.hr_width,
            args.hr_height,
        )
        cuda_sync()
        timing["yolo"] += time.perf_counter() - t0
        for (stream_id, fid), boxes in zip(batch_meta, boxes_list):
            pred_dicts[stream_id][fid] = boxes
        batch_imgs = []
        batch_meta = []

    max_len = max((len(files) for files in files_by_stream.values()), default=0)
    for frame_index in range(max_len):
        for item in stream_items:
            stream_id = item["stream"].stream_id
            files = files_by_stream[stream_id]
            if frame_index >= len(files):
                continue
            path = files[frame_index]
            fid = int(Path(path).stem) + 1
            if not is_detection_frame(args, fid):
                continue
            t0 = time.perf_counter()
            batch_imgs.append(load_raw_as_bgr_chw(path, args.hr_width, args.hr_height, raw_mode))
            batch_meta.append((stream_id, fid))
            timing["read_prepare_vpxdec_frames"] += time.perf_counter() - t0
            if len(batch_imgs) >= args.yolo_batch:
                flush_batch()
    flush_batch()

    per_stream: Dict[str, Dict[str, Any]] = {}
    for item in stream_items:
        stream_id = item["stream"].stream_id
        t0 = time.perf_counter()
        metrics = compute_f1(pred_dicts[stream_id], gt_by_stream[stream_id], args.iou_threshold)
        timing["f1_eval"] += time.perf_counter() - t0
        per_stream[stream_id] = {
            "frames": len(pred_dicts[stream_id]),
            **metrics,
        }
    return per_stream, timing


def run_one_vpxdec_group(
    method: str,
    stream_configs: Sequence[StreamConfig],
    stream_count: int,
    repeat: int,
    args: argparse.Namespace,
    run_dir: str,
    manifest: Dict[str, Any],
) -> List[Dict[str, Any]]:
    selected = list(stream_configs[:stream_count])
    group_name = f"{method}_s{stream_count}_r{repeat}"
    group_dir = os.path.join(run_dir, "vpxdec", group_name)
    latency_dir = os.path.join(run_dir, "latency", group_name)
    os.makedirs(group_dir, exist_ok=True)
    os.makedirs(latency_dir, exist_ok=True)

    processes = []
    log_handles = []
    launcher_t0 = time.perf_counter()
    start_ns = time.perf_counter_ns()
    for stream_cfg in selected:
        output_dir = os.path.join(group_dir, stream_cfg.stream_id)
        os.makedirs(output_dir, exist_ok=True)
        command, profile_name = build_vpxdec_eval_command(
            method, stream_cfg, manifest, args, output_dir
        )
        frame_dir = vpxdec_output_frame_dir(method, stream_cfg, manifest, args, profile_name)
        log_path = os.path.join(output_dir, "subprocess.log")
        log_fh = open(log_path, "w")
        print(
            f"[launch] {METHOD_DISPLAY[method]} streams={stream_count} "
            f"repeat={repeat} stream={stream_cfg.stream_id}",
            flush=True,
        )
        process = subprocess.Popen(command, stdout=log_fh, stderr=subprocess.STDOUT)
        processes.append((stream_cfg, process, output_dir, profile_name, frame_dir, log_path))
        log_handles.append(log_fh)

    failed = []
    for stream_cfg, process, _output_dir, _profile_name, _frame_dir, log_path in processes:
        returncode = process.wait()
        if returncode != 0:
            failed.append((stream_cfg.stream_id, returncode, log_path))
    for log_fh in log_handles:
        log_fh.close()

    if failed:
        stream_id, returncode, log_path = failed[0]
        tail = read_log_tail(log_path)
        raise RuntimeError(
            f"{METHOD_DISPLAY[method]} stream {stream_id} failed with "
            f"exit code {returncode}. Log: {log_path}\n{tail}"
        )

    stream_items = []
    export_times = []
    export_results = {}
    for stream_cfg, _process, output_dir, profile_name, frame_dir, log_path in processes:
        result_path = vpxdec_evaluator_output(method, output_dir, profile_name)
        with open(result_path) as f:
            result = json.load(f)
        export_results[stream_cfg.stream_id] = {
            "result": result,
            "result_path": result_path,
            "log_path": log_path,
            "frame_dir": frame_dir,
        }
        export_times.append(float(result["total_time"]))
        stream_items.append({
            "stream": stream_cfg,
            "frame_dir": frame_dir,
        })

    detection_results, detection_timing = detect_vpxdec_group_outputs(
        method, stream_items, args
    )
    group_total_time_s = (
        (max(export_times) if export_times else 0.0)
        + sum(detection_timing.values())
    )
    launcher_wall_time_s = time.perf_counter() - launcher_t0
    end_ns = start_ns + int(group_total_time_s * 1_000_000_000)
    results: List[Dict[str, Any]] = []
    for stream_cfg, _process, _output_dir, _profile_name, _frame_dir, _log_path in processes:
        export_info = export_results[stream_cfg.stream_id]
        result = export_info["result"]
        detection = detection_results[stream_cfg.stream_id]
        frames = int(detection["frames"])
        latency_path = os.path.join(latency_dir, f"{stream_cfg.stream_id}.jsonl")
        Path(latency_path).touch()
        timing = dict(result.get("timing", {}))
        timing.update(detection_timing)
        worker_result = {
            "event": "done",
            "method": method,
            "method_display": METHOD_DISPLAY[method],
            "stream": stream_cfg.stream_id,
            "streams": stream_count,
            "repeat": repeat,
            "frames": frames,
            "anchors": result.get("anchor_count"),
            "start_ns": start_ns,
            "end_ns": end_ns,
            "elapsed_s": group_total_time_s,
            "launcher_wall_time_s": launcher_wall_time_s,
            "result_json": export_info["result_path"],
            "log_file": export_info["log_path"],
            "latency_file": latency_path,
            "latency_count": 0,
            "latency_p50_ms": None,
            "latency_p95_ms": None,
            "latency_p99_ms": None,
            "f1": detection.get("f1"),
            "precision": detection.get("precision"),
            "recall": detection.get("recall"),
            "tp": detection.get("tp"),
            "fp": detection.get("fp"),
            "fn": detection.get("fn"),
            "timing": timing,
            **window_metadata(args, args.max_frames, timing_includes_warmup=True),
        }
        results.append(worker_result)
        print(
            f"[done] {METHOD_DISPLAY[method]} streams={stream_count} "
            f"repeat={repeat} stream={stream_cfg.stream_id} "
            f"frames={frames} group_time={group_total_time_s:.3f}s",
            flush=True,
        )
    return results


def read_latency_values(paths: Iterable[str]) -> List[float]:
    values: List[float] = []
    for path in paths:
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                values.append(json.loads(line)["latency_ms"])
    return values


def combine_group_results(worker_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not worker_results:
        raise ValueError("No worker results")

    total_frames = sum(int(item["frames"]) for item in worker_results)
    input_frames = sum(int(item.get("input_frames", item["frames"])) for item in worker_results)
    start_ns = min(int(item["start_ns"]) for item in worker_results)
    end_ns = max(int(item["end_ns"]) for item in worker_results)
    total_time_s = (end_ns - start_ns) / 1e9
    latency_values = read_latency_values(item["latency_file"] for item in worker_results)

    method = worker_results[0]["method"]
    stream_count = int(worker_results[0]["streams"])
    repeat = int(worker_results[0]["repeat"])
    f1_values = [
        item["f1"] for item in worker_results
        if item.get("f1") is not None
    ]
    launcher_wall_times = [
        item["launcher_wall_time_s"] for item in worker_results
        if item.get("launcher_wall_time_s") is not None
    ]

    return {
        "method": METHOD_DISPLAY[method],
        "method_key": method,
        "streams": stream_count,
        "repeat": repeat,
        "total_frames": total_frames,
        "input_frames": input_frames,
        "warmup_frames": worker_results[0].get("warmup_frames"),
        "detect_frames": worker_results[0].get("detect_frames"),
        "first_detect_frame": worker_results[0].get("first_detect_frame"),
        "last_detect_frame": worker_results[0].get("last_detect_frame"),
        "timing_includes_warmup": any(bool(item.get("timing_includes_warmup", False)) for item in worker_results),
        "total_time_s": total_time_s,
        "total_fps": total_frames / total_time_s if total_time_s > 0 else 0.0,
        "per_stream_fps": (
            total_frames / total_time_s / stream_count if total_time_s > 0 else 0.0
        ),
        "latency_count": len(latency_values),
        "latency_p50_ms": percentile(latency_values, 50),
        "latency_p95_ms": percentile(latency_values, 95),
        "latency_p99_ms": percentile(latency_values, 99),
        "mean_f1": sum(f1_values) / len(f1_values) if f1_values else None,
        "launcher_wall_time_s": max(launcher_wall_times) if launcher_wall_times else None,
        "streams_detail": list(worker_results),
    }


def write_csv(path: str, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_outputs(
    run_dir: str,
    group_summaries: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    summary_json = os.path.join(run_dir, "summary.json")
    with open(summary_json, "w") as f:
        json.dump({
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "args": vars(args),
            "groups": group_summaries,
        }, f, indent=2)

    summary_fields = [
        "method",
        "streams",
        "repeat",
        "total_frames",
        "input_frames",
        "warmup_frames",
        "detect_frames",
        "first_detect_frame",
        "last_detect_frame",
        "timing_includes_warmup",
        "total_time_s",
        "total_fps",
        "per_stream_fps",
        "launcher_wall_time_s",
        "latency_count",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "mean_f1",
    ]
    write_csv(os.path.join(run_dir, "summary.csv"), group_summaries, summary_fields)
    write_csv(os.path.join(run_dir, "throughput_vs_streams.csv"), group_summaries, [
        "method", "method_key", "streams", "repeat", "total_fps", "per_stream_fps",
        "total_frames", "input_frames", "warmup_frames", "detect_frames",
        "first_detect_frame", "last_detect_frame", "timing_includes_warmup",
        "total_time_s", "launcher_wall_time_s", "mean_f1",
    ])
    write_csv(os.path.join(run_dir, "latency_percentiles.csv"), group_summaries, [
        "method", "method_key", "streams", "repeat",
        "warmup_frames", "detect_frames", "first_detect_frame", "last_detect_frame",
        "latency_count", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms",
    ])
    write_cdf_csv(os.path.join(run_dir, "latency_cdf.csv"), group_summaries, args.cdf_points)


def write_cdf_csv(
    path: str,
    group_summaries: Sequence[Dict[str, Any]],
    cdf_points: int,
) -> None:
    cdf_points = max(2, cdf_points)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "method", "method_key", "streams", "repeat",
                "warmup_frames", "detect_frames", "first_detect_frame", "last_detect_frame",
                "latency_ms", "cdf",
            ],
        )
        writer.writeheader()
        for group in group_summaries:
            paths = [item["latency_file"] for item in group["streams_detail"]]
            values = sorted(read_latency_values(paths))
            if not values:
                continue
            for idx in range(cdf_points):
                q = idx / (cdf_points - 1)
                pos = min(len(values) - 1, int(round(q * (len(values) - 1))))
                writer.writerow({
                    "method": group["method"],
                    "method_key": group["method_key"],
                    "streams": group["streams"],
                    "repeat": group["repeat"],
                    "warmup_frames": group.get("warmup_frames"),
                    "detect_frames": group.get("detect_frames"),
                    "first_detect_frame": group.get("first_detect_frame"),
                    "last_detect_frame": group.get("last_detect_frame"),
                    "latency_ms": values[pos],
                    "cdf": q,
                })


def maybe_plot(run_dir: str, group_summaries: Sequence[Dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[plot] skipped: {exc}", flush=True)
        return

    by_method: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for group in group_summaries:
        by_method[group["method"]].append(group)

    plt.figure(figsize=(7, 5))
    for method, rows in by_method.items():
        rows = sorted(rows, key=lambda item: (item["streams"], item["repeat"]))
        streams = [row["streams"] for row in rows]
        fps = [row["total_fps"] for row in rows]
        plt.plot(streams, fps, marker="o", label=method)
    plt.xlabel("#streams")
    plt.ylabel("E2E throughput (FPS)")
    plt.xticks([1, 2, 3, 4])
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "throughput_vs_streams.png"), dpi=220)
    plt.close()


def print_table(group_summaries: Sequence[Dict[str, Any]]) -> None:
    header = (
        f"{'Method':<15} {'S':>2} {'FPS':>10} {'F1':>8}"
    )
    print("\n" + header)
    print("-" * len(header))
    for row in group_summaries:
        f1 = row["mean_f1"]
        f1_text = f"{f1:.4f}" if f1 is not None else "-"
        print(
            f"{row['method']:<15} {row['streams']:>2} "
            f"{row['total_fps']:>10.2f} "
            f"{f1_text:>8}"
        )


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    args.methods_list = normalize_methods(args.methods)
    args.stream_counts_list = parse_stream_counts(args.stream_counts)
    args.vehicle_classes_list = parse_vehicle_classes(args.vehicle_classes)
    configure_frame_window(args)

    if args.repeats < 1:
        raise ValueError("--repeats must be >= 1")
    if args.yolo_batch < 1:
        raise ValueError("--yolo-batch must be >= 1")
    if any(method in {"neuro", "nemo"} for method in args.methods_list) and not args.manifest:
        raise RuntimeError("Neuro/NEMO benchmark requires --manifest")
    if any(method in {"neuro", "nemo"} for method in args.methods_list) and args.no_f1:
        raise RuntimeError("--no-f1 is not supported by the vpxdec evaluator subprocesses")

    ensure_file(args.yolo_model, "YOLO model")
    if "per_frame_sr" in args.methods_list:
        ensure_file(args.perframe_edsr_engine, "Per-frame EDSR TensorRT engine")
    if any(method in {"neuro", "nemo"} for method in args.methods_list):
        ensure_file(args.edsr_engine, "Neuro/NEMO anchor-SR EDSR TensorRT engine")
    if "neuro" in args.methods_list:
        ensure_file(args.neuro_evaluator, "Neuro evaluator")
    if "nemo" in args.methods_list:
        ensure_file(args.nemo_evaluator, "NEMO evaluator")
    if not args.methods_list:
        raise RuntimeError("No runnable methods selected.")

    stream_configs = build_stream_configs(args)
    manifest = load_manifest(args)
    if max(args.stream_counts_list) > len(stream_configs):
        raise ValueError("Not enough --stream-ids for requested --stream-counts")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "latency"), exist_ok=True)

    group_summaries: List[Dict[str, Any]] = []

    print(f"Run directory: {run_dir}", flush=True)
    print(f"Methods: {', '.join(METHOD_DISPLAY[m] for m in args.methods_list)}", flush=True)
    print("Backend: RACE-style GOP pipeline; video workers/shared memory for Only/Per-frame, synchronous vpxdec pipe reads for Neuro/NEMO", flush=True)
    print(f"GOP frames per stream: {gop_frame_count(args, manifest)}", flush=True)
    print(f"YOLO batch: {args.yolo_batch}", flush=True)
    print(f"Stream counts: {args.stream_counts_list}", flush=True)
    print(f"Input window per stream: {args.max_frames}", flush=True)
    print(
        f"Detection window: frames {args.first_detect_frame}..{args.last_detect_frame} "
        f"({args.detect_frames} frames after {args.warmup_frames} warmup frames)",
        flush=True,
    )
    for cfg in stream_configs[:max(args.stream_counts_list)]:
        print(f"Stream {cfg.stream_id}: {cfg.lr_video}", flush=True)

    for method in args.methods_list:
        for stream_count in args.stream_counts_list:
            for repeat in range(1, args.repeats + 1):
                print(
                    f"\n[start] {METHOD_DISPLAY[method]} streams={stream_count} repeat={repeat}",
                    flush=True,
                )
                worker_results = run_one_race_gop_group(
                    method, stream_configs, stream_count, repeat, args, run_dir, manifest
                )
                group_summary = combine_group_results(worker_results)
                group_summaries.append(group_summary)
                write_outputs(run_dir, group_summaries, args)

    if not args.no_plots:
        maybe_plot(run_dir, group_summaries)
    print_table(group_summaries)
    print(f"\nSaved: {run_dir}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
