from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from RACE.artifacts import Proposal
from RACE.core import CandidatePatch, PlacementEntry


@dataclass
class Cluster:
    cluster_id: str
    frame_id: int
    proposals: list[Proposal]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreparedGOP:
    gop_index: int
    frame_ids: list[int]
    active_frame_ids: list[int]
    submitted_at: float
    ready_at: float
    frames: dict[int, dict[str, np.ndarray]]
    frame_refs: dict[int, dict[str, dict[str, int]]]
    proposals: dict[int, dict[str, list[Proposal]]]
    clusters: dict[int, list[Cluster]]
    candidates: list[CandidatePatch]
    bins: list[Any]
    placements: list[PlacementEntry]
    deferred: list[CandidatePatch]
    cpu_stats: dict[str, float]
    area_stats: dict[str, float | int]
    worker_stats: dict[str, dict[str, float]]


@dataclass
class WorkerGOPJob:
    job_id: str
    gop_index: int
    start_frame: int
    max_frame: int | None
    submitted_at: float


@dataclass
class RawGOPInput:
    gop_index: int
    frame_ids: list[int]
    active_frame_ids: list[int]
    submitted_at: float
    frames: dict[int, dict[str, np.ndarray]]
    frame_refs: dict[int, dict[str, dict[str, int]]]
    proposals: dict[int, dict[str, list[Proposal]]]
    raw_proposal_count: int
    raw_proposal_area: int
    decode_seconds: float
    proposal_seconds: float
    proposal_bgsub_seconds: float
    proposal_morphology_seconds: float
    proposal_contour_seconds: float
    proposal_consolidate_seconds: float
    proposal_split_seconds: float
    proposal_materialize_seconds: float
    worker_stats: dict[str, dict[str, float]]
    collect_seconds: float = 0.0
    proposal_sync_overhead_seconds: float = 0.0


def _float_field(values: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    return float(values.get(key, default) or 0.0)


def _int_field(values: Mapping[str, Any], key: str, default: int = 0) -> int:
    return int(values.get(key, default) or 0)


def candidate_snapshot(candidate: CandidatePatch) -> dict[str, Any]:
    """Serialize a candidate patch into the runtime_stats debug schema."""

    x, y, w, h = candidate.orig_bbox
    return {
        "cluster_id": candidate.cluster_id,
        "camera_id": candidate.cam_id,
        "frame_id": candidate.frame_id,
        "bbox": [int(x), int(y), int(w), int(h)],
        "patch_width": int(candidate.w),
        "patch_height": int(candidate.h),
        "importance": float(candidate.importance),
        "metadata": candidate.metadata,
    }


def placement_snapshot(placement: PlacementEntry) -> dict[str, Any]:
    """Serialize an SR placement into the runtime_stats debug schema."""

    x, y, w, h = placement.orig_bbox
    return {
        "cluster_id": placement.cluster_id,
        "camera_id": placement.cam_id,
        "frame_id": placement.frame_id,
        "bbox": [int(x), int(y), int(w), int(h)],
        "bin_idx": int(placement.bin_idx),
        "bin_bbox": [int(placement.bx), int(placement.by), int(placement.bw), int(placement.bh)],
        "orig_width": int(placement.orig_w),
        "orig_height": int(placement.orig_h),
        "importance": float(placement.importance),
        "metadata": placement.metadata,
    }


def build_runtime_stats_record(
    prepared: PreparedGOP,
    *,
    bin_width: int,
    bin_height: int,
    sr_launch_plan: Sequence[int],
    sr_launch_policy: str,
    sr_timing: Mapping[str, Any],
    transfer_timing: Mapping[str, Any],
    detect_timing: Mapping[str, Any],
    gpu_total_seconds: float,
) -> dict[str, Any]:
    """Build one stable runtime_stats record for a processed GOP.

    The field names here intentionally match the historical
    runtime_stats.json schema so analysis scripts keep working while the
    runtime implementation is refactored.
    """

    record: dict[str, Any] = {
        "gop_index": int(prepared.gop_index),
        "frame_ids": list(prepared.frame_ids),
        "active_frame_ids": list(prepared.active_frame_ids),
        "num_candidates": len(prepared.candidates),
        "num_placements": len(prepared.placements),
        "num_deferred": len(prepared.deferred),
        "bin_width": int(bin_width),
        "bin_height": int(bin_height),
        "sr_launch_plan": [int(item) for item in sr_launch_plan],
        "sr_launch_policy": sr_launch_policy,
        "sr_seconds": _float_field(sr_timing, "sr_seconds"),
        "sr_materialize_seconds": _float_field(sr_timing, "sr_materialize_seconds"),
        "sr_materialize_bin_init_seconds": _float_field(sr_timing, "sr_materialize_bin_init_seconds"),
        "sr_materialize_patch_resize_seconds": _float_field(sr_timing, "sr_materialize_patch_resize_seconds"),
        "sr_materialize_patch_paste_seconds": _float_field(sr_timing, "sr_materialize_patch_paste_seconds"),
        "sr_copy_seconds": _float_field(sr_timing, "sr_copy_seconds"),
        "sr_inference_seconds": _float_field(sr_timing, "sr_inference_seconds"),
        "detect_seconds": _float_field(detect_timing, "detect_seconds"),
        "detect_batch_plan": [int(item) for item in detect_timing.get("detect_batch_plan", [])],
        "detect_engine_max_batch": _int_field(detect_timing, "detect_engine_max_batch", 1),
        "detect_engine_opt_batch": _int_field(detect_timing, "detect_engine_opt_batch", 1),
        "detect_input_count": _int_field(detect_timing, "detect_input_count"),
        "detect_frame_copy_seconds": _float_field(transfer_timing, "detect_frame_copy_seconds"),
        "detect_frame_h2d_seconds": _float_field(transfer_timing, "detect_frame_h2d_seconds"),
        "detect_frame_gpu_convert_seconds": _float_field(transfer_timing, "detect_frame_gpu_convert_seconds"),
        "frame_transfer_mode": str(transfer_timing.get("frame_transfer_mode", "direct")),
        "detect_blend_seconds": _float_field(detect_timing, "detect_blend_seconds"),
        "detect_to_tensor_seconds": _float_field(detect_timing, "detect_to_tensor_seconds"),
        "detect_preprocess_seconds": _float_field(detect_timing, "detect_preprocess_seconds"),
        "detect_trt_seconds": _float_field(detect_timing, "detect_trt_seconds"),
        "detect_trt_setup_seconds": _float_field(detect_timing, "detect_trt_setup_seconds"),
        "detect_trt_enqueue_seconds": _float_field(detect_timing, "detect_trt_enqueue_seconds"),
        "detect_trt_sync_seconds": _float_field(detect_timing, "detect_trt_sync_seconds"),
        "detect_parse_seconds": _float_field(detect_timing, "detect_parse_seconds"),
        "detect_save_seconds": _float_field(detect_timing, "detect_save_seconds"),
        "gpu_total_seconds": float(gpu_total_seconds or 0.0),
        "worker_stats_by_camera": prepared.worker_stats,
        "candidate_snapshots": [
            candidate_snapshot(candidate)
            for candidate in prepared.candidates
        ],
        "placement_snapshots": [
            placement_snapshot(placement)
            for placement in prepared.placements
        ],
        "deferred_snapshots": [
            candidate_snapshot(candidate)
            for candidate in prepared.deferred
        ],
    }
    record.update(prepared.cpu_stats)
    record.update(prepared.area_stats)
    return record
