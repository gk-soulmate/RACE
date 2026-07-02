from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Sequence

import RACE.core as race_core
from RACE.core import Bin, CandidatePatch, PlacementEntry, normalize_candidate_importance

RAW_BIN_AREA_640_360 = 640 * 360
RAW_BIN_AREA_256_256 = 256 * 256


@dataclass
class RawProposalPlan:
    """End-to-end raw proposal SR plan.

    Each selected proposal owns one SR canvas. This isolates the benefit of
    compact packing by keeping the enhanced target count aligned with Full RACE
    while disabling both cross-camera deduplication and multi-object packing.
    """

    candidates: list[CandidatePatch]
    selected_candidates: list[CandidatePatch]
    bins: list[Bin]
    placements: list[PlacementEntry]
    deferred_candidates: list[CandidatePatch]
    stats: dict[str, float | int]


def _bbox_area(bbox: tuple[int, int, int, int]) -> int:
    _, _, w, h = bbox
    return max(0, int(w)) * max(0, int(h))


def _estimate_bin_count(total_area: float, bin_area: int) -> int:
    if total_area <= 0:
        return 0
    return int(math.ceil(float(total_area) / float(bin_area)))


def _scaled_size_for_bin(candidate: CandidatePatch) -> tuple[int, int] | None:
    """Return proposal size inside a 256x256 padded canvas."""

    ow, oh = int(candidate.w), int(candidate.h)
    if ow <= 0 or oh <= 0:
        return None
    if ow > race_core.BIN_W or oh > race_core.BIN_H:
        scale = min(race_core.BIN_W / float(ow), race_core.BIN_H / float(oh))
        ow = max(1, int(round(ow * scale)))
        oh = max(1, int(round(oh * scale)))
    return ow, oh


def build_raw_proposal_plan(
    candidates: Sequence[CandidatePatch],
    *,
    target_count: int,
    sr_batch_size: int = 8,
) -> RawProposalPlan:
    """Select top-N raw proposals and assign each to an independent SR bin."""

    started = time.perf_counter()
    candidates = list(candidates)
    normalize_candidate_importance(candidates)

    sort_started = time.perf_counter()
    queue = sorted(
        candidates,
        key=lambda c: (
            -float(c.importance),
            -(c.w * c.h),
            c.frame_id,
            c.cam_id,
            c.cluster_id,
        ),
    )
    sort_seconds = time.perf_counter() - sort_started

    selected: list[CandidatePatch] = []
    deferred: list[CandidatePatch] = []
    placements: list[PlacementEntry] = []
    bins: list[Bin] = []
    target_count = max(0, int(target_count))
    sr_batch_size = max(1, int(sr_batch_size))

    place_started = time.perf_counter()
    for candidate in queue:
        if len(selected) >= target_count:
            deferred.append(candidate)
            continue
        scaled = _scaled_size_for_bin(candidate)
        if scaled is None:
            deferred.append(candidate)
            continue
        bw, bh = scaled
        bin_idx = len(bins)
        bins.append(Bin(int(race_core.BIN_W), int(race_core.BIN_H)))
        selected.append(candidate)
        metadata = dict(candidate.metadata)
        metadata.update(
            {
                "baseline": "raw_proposal_sr",
                "raw_one_proposal_per_bin": True,
            }
        )
        placements.append(
            PlacementEntry(
                cluster_id=candidate.cluster_id,
                cam_id=candidate.cam_id,
                frame_id=candidate.frame_id,
                bin_idx=bin_idx,
                bx=0,
                by=0,
                bw=int(bw),
                bh=int(bh),
                orig_bbox=candidate.orig_bbox,
                orig_w=int(candidate.w),
                orig_h=int(candidate.h),
                importance=float(candidate.importance),
                metadata=metadata,
            )
        )
    place_seconds = time.perf_counter() - place_started

    padding_bins = 0
    if bins:
        padding_bins = (-len(bins)) % sr_batch_size
        for _ in range(padding_bins):
            bins.append(Bin(int(race_core.BIN_W), int(race_core.BIN_H)))

    stats: dict[str, float | int] = {
        "candidate_sort_seconds": sort_seconds,
        "admission_seconds": place_seconds,
        "compact_pack_seconds": 0.0,
        "render_bin_seconds": 0.0,
        "repack_count": 0,
        "free_rect_count": len(bins),
        "raw_budget_count": target_count,
        "raw_selected_count": len(selected),
        "raw_padding_bin_count": padding_bins,
        "raw_sr_batch_size": sr_batch_size,
        "packing_seconds": time.perf_counter() - started,
    }
    return RawProposalPlan(
        candidates=candidates,
        selected_candidates=selected,
        bins=bins,
        placements=placements,
        deferred_candidates=deferred,
        stats=stats,
    )


def build_raw_proposal_area_stats(
    *,
    raw_proposal_count: int,
    raw_proposal_area: float,
    plan: RawProposalPlan,
    target_count: int,
) -> dict[str, Any]:
    """Summarize the no-dedup, one-proposal-per-bin SR workload."""

    candidate_area = sum(_bbox_area(candidate.orig_bbox) for candidate in plan.candidates)
    placed_area = sum(_bbox_area(placement.orig_bbox) for placement in plan.placements)
    deferred_area = sum(_bbox_area(candidate.orig_bbox) for candidate in plan.deferred_candidates)
    sr_canvas_pixels = len(plan.bins) * int(race_core.BIN_W) * int(race_core.BIN_H)
    return {
        "baseline_mode": "raw_proposal_sr",
        "cross_camera_dedup": False,
        "raw_proposal_count": int(raw_proposal_count),
        "raw_proposal_area": float(raw_proposal_area),
        "dedup_candidate_count": len(plan.candidates),
        "dedup_candidate_area": candidate_area,
        "placed_candidate_count": len(plan.placements),
        "placed_candidate_area": placed_area,
        "max_sr_bins": int(target_count),
        "budget_selected_candidate_count": len(plan.selected_candidates),
        "budget_deferred_candidate_count": max(0, len(plan.candidates) - len(plan.selected_candidates)),
        "deferred_candidate_count": len(plan.deferred_candidates),
        "deferred_candidate_area": deferred_area,
        "opened_bin_count": len(plan.bins),
        "sr_canvas_pixels": sr_canvas_pixels,
        "placed_pixels": placed_area,
        "fill_ratio": (float(placed_area) / float(sr_canvas_pixels)) if sr_canvas_pixels > 0 else 0.0,
        "raw_bins_640x360": _estimate_bin_count(raw_proposal_area, RAW_BIN_AREA_640_360),
        "raw_bins_256x256": _estimate_bin_count(raw_proposal_area, RAW_BIN_AREA_256_256),
        "dedup_bins_640x360": _estimate_bin_count(candidate_area, RAW_BIN_AREA_640_360),
        "dedup_bins_256x256": _estimate_bin_count(candidate_area, RAW_BIN_AREA_256_256),
        "raw_budget_count": int(target_count),
        "raw_selected_count": len(plan.selected_candidates),
        "raw_padding_bin_count": int(plan.stats.get("raw_padding_bin_count", 0)),
        "raw_sr_batch_size": int(plan.stats.get("raw_sr_batch_size", 8)),
    }
