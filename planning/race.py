from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import cv2
import numpy as np

from RACE.artifacts import HomographyArtifactLoader, Proposal
from RACE.core import (
    BIN_H,
    BIN_W,
    Bin,
    CandidatePatch,
    PlacementEntry,
    compute_importance,
    compute_view_quality,
    normalize_candidate_importance,
    pack_objects,
    select_best_view,
    select_candidates_under_bin_budget,
)

RAW_BIN_AREA_640_360 = 640 * 360
RAW_BIN_AREA_256_256 = 256 * 256


def _bbox_area(bbox: tuple[int, int, int, int]) -> int:
    _, _, w, h = bbox
    return max(0, int(w)) * max(0, int(h))


def _estimate_bin_count(total_area: float, bin_area: int) -> int:
    if total_area <= 0:
        return 0
    return int(math.ceil(float(total_area) / float(bin_area)))


class _UnionFind:
    def __init__(self, nodes: list[tuple[str, str]]):
        self.parent = {node: node for node in nodes}
        self.cameras = {node: {node[0]} for node in nodes}

    def find(self, node: tuple[str, str]) -> tuple[str, str]:
        while self.parent[node] != node:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]
        return node

    def try_union(self, a: tuple[str, str], b: tuple[str, str]) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.cameras[ra] & self.cameras[rb]:
            return False
        if len(self.cameras[ra]) < len(self.cameras[rb]):
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.cameras[ra] = self.cameras[ra] | self.cameras[rb]
        return True

    def components(self) -> list[list[tuple[str, str]]]:
        grouped = defaultdict(list)
        for node in self.parent:
            grouped[self.find(node)].append(node)
        return list(grouped.values())


def _point_in_hull(point: tuple[float, float], hull: np.ndarray | None, margin: float) -> bool:
    if hull is None:
        return True
    dist = cv2.pointPolygonTest(hull, (float(point[0]), float(point[1])), measureDist=True)
    return dist >= -margin


def _project_point(H: np.ndarray, point: tuple[float, float]) -> np.ndarray:
    vec = np.array([point[0], point[1], 1.0], dtype=np.float32)
    proj = H @ vec
    return proj[:2] / proj[2]


class RaceProposalMatcher:
    """Cluster same-object proposals across cameras for the RACE plan."""

    def __init__(
        self,
        homography_loader: HomographyArtifactLoader,
        *,
        cluster_cls: type[Any],
        min_pair_f1: float = 0.5,
        score_floor: float = 0.0,
    ):
        self.homography_loader = homography_loader
        self.cluster_cls = cluster_cls
        self.min_pair_f1 = min_pair_f1
        self.score_floor = score_floor
        self.strong_pairs = [
            pair for pair in homography_loader.iter_pairs()
            if pair.pair_f1 >= min_pair_f1 and pair.tau > 0
        ]

    def match_frame(
        self,
        frame_id: int,
        proposals_by_camera: dict[str, list[Proposal]],
    ) -> list[Any]:
        """Build cross-camera proposal clusters for one frame."""

        nodes = []
        proposal_by_key: dict[tuple[str, str], Proposal] = {}
        for cam_id, proposals in proposals_by_camera.items():
            for proposal in proposals:
                key = (cam_id, proposal.proposal_id)
                nodes.append(key)
                proposal_by_key[key] = proposal
        if not nodes:
            return []

        edges: list[tuple[float, float, tuple[str, str], tuple[str, str]]] = []
        for pair in self.strong_pairs:
            src_props = proposals_by_camera.get(pair.src_cam, [])
            ref_props = proposals_by_camera.get(pair.ref_cam, [])
            if not src_props or not ref_props:
                continue

            src_filtered = [
                proposal for proposal in src_props
                if _point_in_hull(proposal.bottom_center, pair.hull_src, pair.margin)
            ]
            ref_filtered = [
                proposal for proposal in ref_props
                if _point_in_hull(proposal.bottom_center, pair.hull_ref, pair.margin)
            ]
            if not src_filtered or not ref_filtered:
                continue

            projected = {
                proposal.proposal_id: _project_point(pair.H, proposal.bottom_center)
                for proposal in src_filtered
            }
            for src_proposal in src_filtered:
                proj = projected[src_proposal.proposal_id]
                for ref_proposal in ref_filtered:
                    ref_pt = np.array(ref_proposal.bottom_center, dtype=np.float32)
                    distance = float(np.linalg.norm(proj - ref_pt))
                    if distance > pair.tau:
                        continue
                    score = 1.0 - distance / pair.tau if pair.tau > 0 else 0.0
                    if score < self.score_floor:
                        continue
                    edges.append(
                        (
                            score,
                            distance,
                            (src_proposal.camera_id, src_proposal.proposal_id),
                            (ref_proposal.camera_id, ref_proposal.proposal_id),
                        )
                    )

        edges.sort(key=lambda item: (-item[0], item[1], item[2][1], item[3][1]))
        uf = _UnionFind(nodes)
        for score, distance, u, v in edges:
            _ = score, distance
            uf.try_union(u, v)

        clusters = []
        for cluster_idx, component in enumerate(uf.components()):
            proposals = [proposal_by_key[node] for node in component]
            clusters.append(
                self.cluster_cls(
                    cluster_id=f"f{frame_id:06d}_c{cluster_idx:04d}",
                    frame_id=frame_id,
                    proposals=sorted(proposals, key=lambda p: (p.camera_id, p.proposal_id)),
                )
            )
        return clusters


def build_ranked_candidates(
    frame_ids: Sequence[int],
    clusters_by_frame: dict[int, Iterable[Any]],
    frames_by_frame: dict[int, dict[str, Any]],
    *,
    debug_gop_index: int | None = None,
) -> tuple[list[CandidatePatch], float]:
    """Select the best camera view for each cluster and rank SR candidates."""

    candidates: list[CandidatePatch] = []
    ranking_seconds = 0.0

    for frame_id in frame_ids:
        t0 = time.time()
        for cluster in clusters_by_frame.get(frame_id, []):
            obj_views = {proposal.camera_id: proposal.bbox for proposal in cluster.proposals}
            frame_map = frames_by_frame[frame_id]
            debug_label = None
            if debug_gop_index is not None:
                debug_label = f"gop={debug_gop_index} frame={frame_id} cluster={cluster.cluster_id}"
            q_scores = compute_view_quality(frame_map, obj_views, debug_label=debug_label)
            if not q_scores:
                continue
            best_cam = select_best_view(q_scores)
            frame = frame_map.get(best_cam)
            if frame is None:
                continue
            bbox = obj_views[best_cam]
            _, _, bw, bh = bbox
            if bw <= 0 or bh <= 0:
                continue
            importance = compute_importance(obj_views, q_scores, best_cam, debug_label=debug_label)
            candidates.append(
                CandidatePatch(
                    cluster_id=cluster.cluster_id,
                    cam_id=best_cam,
                    frame_id=frame_id,
                    patch=None,
                    # Keep only bbox/shape metadata here. The GPU later
                    # crops from the full copied frame, avoiding per-patch
                    # CPU materialization and H2D copies.
                    orig_bbox=bbox,
                    importance=importance,
                    metadata={
                        "member_cameras": [proposal.camera_id for proposal in cluster.proposals],
                        "proposal_ids": [proposal.proposal_id for proposal in cluster.proposals],
                        "q_scores": q_scores,
                    },
                    patch_w=int(bw),
                    patch_h=int(bh),
                )
            )
        ranking_seconds += time.time() - t0

    return candidates, ranking_seconds


def build_compact_packing_plan(
    candidates: list[CandidatePatch],
    max_sr_bins: int,
) -> tuple[
    list[CandidatePatch],
    list[Any],
    list[Any],
    list[CandidatePatch],
    list[CandidatePatch],
    dict[str, float | int],
]:
    """Apply RACE candidate normalization, bin budget admission, and packing."""

    normalize_candidate_importance(candidates)
    packing_profile: dict[str, float | int] = {}
    selected_candidates, budget_deferred = select_candidates_under_bin_budget(
        candidates,
        max_sr_bins,
        profile=packing_profile,
    )
    bins, placements, invalid_deferred = pack_objects(selected_candidates, profile=packing_profile)
    deferred = budget_deferred + invalid_deferred
    return selected_candidates, bins, placements, deferred, budget_deferred, packing_profile


def _scaled_bin_size(candidate: CandidatePatch) -> tuple[int, int] | None:
    ow, oh = int(candidate.w), int(candidate.h)
    if ow <= 0 or oh <= 0:
        return None
    if ow > BIN_W or oh > BIN_H:
        scale = min(BIN_W / float(ow), BIN_H / float(oh))
        ow = max(1, int(round(ow * scale)))
        oh = max(1, int(round(oh * scale)))
    return ow, oh


def build_one_candidate_per_bin_plan(
    candidates: list[CandidatePatch],
    max_sr_bins: int | None,
    *,
    apply_budget: bool,
) -> tuple[
    list[CandidatePatch],
    list[Any],
    list[Any],
    list[CandidatePatch],
    list[CandidatePatch],
    dict[str, float | int],
]:
    """Build an ablation plan without compact max-rects packing."""

    normalize_candidate_importance(candidates)
    packing_profile: dict[str, float | int] = {
        "no_compact_packing": 1,
        "compact_pack_seconds": 0.0,
        "render_bin_seconds": 0.0,
        "repack_count": 1,
    }
    if apply_budget:
        budget = int(max_sr_bins or 0)
        ranked = sorted(
            candidates,
            key=lambda candidate: (
                -float(candidate.importance),
                candidate.frame_id,
                candidate.cam_id,
                candidate.cluster_id,
            ),
        )
        if budget > 0:
            selected_candidates = ranked[:budget]
            budget_deferred = ranked[budget:]
        else:
            selected_candidates = ranked
            budget_deferred = []
        packing_profile["admission_seconds"] = 0.0
        packing_profile["candidate_sort_seconds"] = 0.0
    else:
        selected_candidates = list(candidates)
        budget_deferred = []

    bins: list[Bin] = []
    placements: list[PlacementEntry] = []
    invalid_deferred: list[CandidatePatch] = []
    for candidate in selected_candidates:
        scaled = _scaled_bin_size(candidate)
        if scaled is None:
            invalid_deferred.append(candidate)
            continue
        bw, bh = scaled
        bin_idx = len(bins)
        current_bin = Bin(BIN_W, BIN_H)
        current_bin.place(None, 0, 0, bw, bh)
        bins.append(current_bin)
        placements.append(
            PlacementEntry(
                cluster_id=candidate.cluster_id,
                cam_id=candidate.cam_id,
                frame_id=candidate.frame_id,
                bin_idx=bin_idx,
                bx=0,
                by=0,
                bw=bw,
                bh=bh,
                orig_bbox=candidate.orig_bbox,
                orig_w=candidate.w,
                orig_h=candidate.h,
                importance=float(candidate.importance),
                metadata=dict(candidate.metadata),
            )
        )
    packing_profile["free_rect_count"] = sum(len(current_bin.free) for current_bin in bins)
    deferred = budget_deferred + invalid_deferred
    return selected_candidates, bins, placements, deferred, budget_deferred, packing_profile


def build_race_area_stats(
    *,
    baseline_mode: str,
    cross_camera_dedup: bool,
    raw_proposal_count: int,
    raw_proposal_area: float,
    candidates: Sequence[CandidatePatch],
    selected_candidates: Sequence[CandidatePatch],
    budget_deferred: Sequence[CandidatePatch],
    deferred: Sequence[CandidatePatch],
    bins: Sequence[Any],
    placements: Sequence[Any],
    max_sr_bins: int,
    bin_width: int,
    bin_height: int,
) -> dict[str, Any]:
    """Summarize RACE candidate admission, packing, and canvas utilization."""

    dedup_candidate_area = sum(_bbox_area(candidate.orig_bbox) for candidate in candidates)
    placed_candidate_area = sum(_bbox_area(placement.orig_bbox) for placement in placements)
    deferred_candidate_area = sum(_bbox_area(candidate.orig_bbox) for candidate in deferred)
    sr_canvas_pixels = len(bins) * int(bin_width) * int(bin_height)
    return {
        "baseline_mode": baseline_mode,
        "cross_camera_dedup": cross_camera_dedup,
        "raw_proposal_count": raw_proposal_count,
        "raw_proposal_area": raw_proposal_area,
        "dedup_candidate_count": len(candidates),
        "dedup_candidate_area": dedup_candidate_area,
        "placed_candidate_count": len(placements),
        "placed_candidate_area": placed_candidate_area,
        "max_sr_bins": max_sr_bins,
        "budget_selected_candidate_count": len(selected_candidates),
        "budget_deferred_candidate_count": len(budget_deferred),
        "deferred_candidate_count": len(deferred),
        "deferred_candidate_area": deferred_candidate_area,
        "opened_bin_count": len(bins),
        "sr_canvas_pixels": sr_canvas_pixels,
        "placed_pixels": placed_candidate_area,
        "fill_ratio": (float(placed_candidate_area) / float(sr_canvas_pixels)) if sr_canvas_pixels > 0 else 0.0,
        "raw_bins_640x360": _estimate_bin_count(raw_proposal_area, RAW_BIN_AREA_640_360),
        "raw_bins_256x256": _estimate_bin_count(raw_proposal_area, RAW_BIN_AREA_256_256),
        "dedup_bins_640x360": _estimate_bin_count(dedup_candidate_area, RAW_BIN_AREA_640_360),
        "dedup_bins_256x256": _estimate_bin_count(dedup_candidate_area, RAW_BIN_AREA_256_256),
    }
