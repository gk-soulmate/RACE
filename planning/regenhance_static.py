from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F

import RACE.core as race_core
from RACE.artifacts import Proposal
from RACE.core import (
    CandidatePatch,
    PlacementEntry,
    compute_importance,
    compute_view_quality,
    normalize_candidate_importance,
    select_best_view,
)


@dataclass(frozen=True)
class MBKey:
    frame_id: int
    cam_id: str
    mx: int
    my: int


@dataclass
class MBCell:
    key: MBKey
    importance: float
    source_candidates: set[str] = field(default_factory=set)


@dataclass
class RegionBox:
    region_id: str
    frame_id: int
    cam_id: str
    bbox: tuple[int, int, int, int]
    mb_count: int
    importance_sum: float
    candidate_ids: set[str] = field(default_factory=set)

    @property
    def importance(self) -> float:
        return self.importance_sum / float(max(1, self.mb_count))

    @property
    def w(self) -> int:
        return max(0, int(self.bbox[2]))

    @property
    def h(self) -> int:
        return max(0, int(self.bbox[3]))


@dataclass
class RegenHancePlan:
    candidates: list[CandidatePatch]
    selected_candidates: list[CandidatePatch]
    deferred_candidates: list[CandidatePatch]
    bins: list[Any]
    placements: list[PlacementEntry]
    deferred_regions: list[RegionBox]
    stats: dict[str, float | int]


def blend_back_frames_torch_rotated(
    frames_lr: list[np.ndarray | torch.Tensor] | torch.Tensor,
    sr_bins: list[torch.Tensor],
    placements_by_frame: Iterable[Iterable[PlacementEntry]],
    *,
    scale: int = race_core.SCALE,
    device: str | torch.device | None = None,
) -> list[torch.Tensor]:
    """Blend RegenHance placements, rotating packed SR regions back if needed."""

    placements_list = [list(placements) for placements in placements_by_frame]
    frame_batch = _as_bgr_batch_tensor(frames_lr, device=device)
    if int(frame_batch.shape[0]) != len(placements_list):
        raise ValueError(
            f"Expected one placement list per frame, got {int(frame_batch.shape[0])} frames "
            f"and {len(placements_list)} placement lists"
        )

    frame_hr_batch = F.interpolate(
        frame_batch,
        scale_factor=scale,
        mode="bilinear",
        align_corners=False,
    )
    for frame_idx, placements in enumerate(placements_list):
        frame_hr = frame_hr_batch[frame_idx]
        for entry in placements:
            if entry.bin_idx >= len(sr_bins):
                continue
            sr_bin = sr_bins[entry.bin_idx]
            sx1, sy1 = int(entry.bx) * scale, int(entry.by) * scale
            sx2 = sx1 + int(entry.bw) * scale
            sy2 = sy1 + int(entry.bh) * scale
            sr_patch = sr_bin[:, sy1:sy2, sx1:sx2]
            if entry.metadata.get("rotated", False):
                sr_patch = torch.rot90(sr_patch, k=-1, dims=(1, 2)).contiguous()

            x, y, w, h = entry.orig_bbox
            dx1, dy1 = int(x) * scale, int(y) * scale
            dx2 = min(int(frame_hr.shape[2]), (int(x) + int(w)) * scale)
            dy2 = min(int(frame_hr.shape[1]), (int(y) + int(h)) * scale)
            dw, dh = dx2 - dx1, dy2 - dy1
            if dw <= 0 or dh <= 0 or sr_patch.numel() == 0:
                continue
            if sr_patch.shape[1] != dh or sr_patch.shape[2] != dw:
                sr_patch = F.interpolate(
                    sr_patch.unsqueeze(0),
                    size=(dh, dw),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            frame_hr[:, dy1:dy2, dx1:dx2] = sr_patch
    return list(frame_hr_batch)


def _as_bgr_batch_tensor(
    frames: list[np.ndarray | torch.Tensor] | torch.Tensor,
    *,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    if torch.is_tensor(frames):
        tensor = frames
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim == 4 and tensor.shape[1] != 3 and tensor.shape[-1] == 3:
            tensor = tensor.permute(0, 3, 1, 2)
        if tensor.ndim != 4 or tensor.shape[1] != 3:
            raise ValueError(f"Expected BCHW or BHWC 3-channel tensor batch, got shape={tuple(tensor.shape)}")
        if device is not None:
            tensor = tensor.to(device=device)
        return tensor.float().contiguous()

    tensors: list[torch.Tensor] = []
    for frame in frames:
        if torch.is_tensor(frame):
            tensor = frame
            if tensor.ndim == 3 and tensor.shape[0] != 3 and tensor.shape[-1] == 3:
                tensor = tensor.permute(2, 0, 1)
        else:
            tensor = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1)
        if tensor.ndim != 3 or tensor.shape[0] != 3:
            raise ValueError(f"Expected CHW or HWC 3-channel frame, got shape={tuple(tensor.shape)}")
        if device is not None:
            tensor = tensor.to(device=device)
        tensors.append(tensor.float().contiguous())
    if not tensors:
        target_device = torch.device(device) if device is not None else torch.device("cpu")
        return torch.empty((0, 3, 0, 0), device=target_device, dtype=torch.float32)
    return torch.stack(tensors, dim=0).float().contiguous()


def build_regenhance_static_plan(
    *,
    frame_ids: Iterable[int],
    frames: dict[int, dict[str, np.ndarray]],
    proposals: dict[int, dict[str, list[Proposal]]],
    mb_size: int = 16,
    sr_batch_size: int = 4,
) -> RegenHancePlan:
    """Build RegenHance-static bins from all proposals without camera dedup."""

    started = time.time()
    candidates, clusters_by_frame = _proposal_candidates(
        frame_ids=frame_ids,
        frames=frames,
        proposals=proposals,
    )
    _ = clusters_by_frame
    ranking_seconds = time.time() - started

    packing_started = time.time()
    normalize_candidate_importance(candidates)
    capacity_mbs = int(
        (int(race_core.BIN_W) * int(race_core.BIN_H) * int(sr_batch_size))
        // max(1, int(mb_size) * int(mb_size))
    )
    selected_candidates, deferred_candidates, selected_mbs = _select_mbs_by_proposal_priority(
        candidates,
        frames=frames,
        mb_size=mb_size,
        capacity_mbs=capacity_mbs,
    )
    region_boxes = _region_boxes_from_mbs(selected_mbs, frames=frames, mb_size=mb_size)
    bins, placements, deferred_regions = _pack_region_boxes(
        region_boxes,
        sr_batch_size=sr_batch_size,
    )
    packing_seconds = time.time() - packing_started

    selected_mb_count = len(selected_mbs)
    placed_mb_count = sum(int(placement.metadata.get("mb_count", 0)) for placement in placements)
    deferred_region_mb_count = sum(region.mb_count for region in deferred_regions)
    stats: dict[str, float | int] = {
        "regenhance_static": 1,
        "regenhance_mb_size": int(mb_size),
        "regenhance_sr_batch_size": int(sr_batch_size),
        "regenhance_capacity_mbs": int(capacity_mbs),
        "regenhance_selected_mb_count": int(selected_mb_count),
        "regenhance_placed_mb_count": int(placed_mb_count),
        "regenhance_deferred_region_count": int(len(deferred_regions)),
        "regenhance_deferred_region_mb_count": int(deferred_region_mb_count),
        "regenhance_region_count": int(len(region_boxes)),
        "ranking_seconds": float(ranking_seconds),
        "packing_seconds": float(packing_seconds),
        "candidate_sort_seconds": 0.0,
        "admission_seconds": 0.0,
        "compact_pack_seconds": float(packing_seconds),
        "render_bin_seconds": 0.0,
        "repack_count": 1,
        "free_rect_count": sum(len(current_bin.free) for current_bin in bins),
    }
    return RegenHancePlan(
        candidates=candidates,
        selected_candidates=selected_candidates,
        deferred_candidates=deferred_candidates,
        bins=bins,
        placements=placements,
        deferred_regions=deferred_regions,
        stats=stats,
    )


def _proposal_candidates(
    *,
    frame_ids: Iterable[int],
    frames: dict[int, dict[str, np.ndarray]],
    proposals: dict[int, dict[str, list[Proposal]]],
) -> tuple[list[CandidatePatch], dict[int, list[Any]]]:
    candidates: list[CandidatePatch] = []
    clusters_by_frame: dict[int, list[Any]] = {}
    for frame_id in frame_ids:
        frame_map = frames.get(int(frame_id), {})
        clusters = []
        cluster_idx = 0
        for cam_id in sorted(proposals.get(int(frame_id), {})):
            for proposal in proposals.get(int(frame_id), {}).get(cam_id, []):
                bbox = proposal.bbox
                _, _, bw, bh = bbox
                if bw <= 0 or bh <= 0 or cam_id not in frame_map:
                    continue
                obj_views = {cam_id: bbox}
                q_scores = compute_view_quality(frame_map, obj_views)
                if not q_scores:
                    continue
                best_cam = select_best_view(q_scores)
                importance = compute_importance(obj_views, q_scores, best_cam)
                cluster_id = f"f{int(frame_id):06d}_{cam_id}_rh{cluster_idx:04d}"
                clusters.append(
                    {
                        "cluster_id": cluster_id,
                        "frame_id": int(frame_id),
                        "proposals": [proposal],
                        "metadata": {"baseline": "regenhance_static"},
                    }
                )
                candidates.append(
                    CandidatePatch(
                        cluster_id=cluster_id,
                        cam_id=cam_id,
                        frame_id=int(frame_id),
                        patch=None,
                        orig_bbox=bbox,
                        importance=importance,
                        metadata={
                            "baseline": "regenhance_static",
                            "member_cameras": [cam_id],
                            "proposal_ids": [proposal.proposal_id],
                            "q_scores": q_scores,
                        },
                        patch_w=int(bw),
                        patch_h=int(bh),
                    )
                )
                cluster_idx += 1
        clusters_by_frame[int(frame_id)] = clusters
    return candidates, clusters_by_frame


def _select_mbs_by_proposal_priority(
    candidates: list[CandidatePatch],
    *,
    frames: dict[int, dict[str, np.ndarray]],
    mb_size: int,
    capacity_mbs: int,
) -> tuple[list[CandidatePatch], list[CandidatePatch], dict[MBKey, MBCell]]:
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
    selected: list[CandidatePatch] = []
    deferred: list[CandidatePatch] = []
    selected_mbs: dict[MBKey, MBCell] = {}

    for candidate in queue:
        frame = frames.get(candidate.frame_id, {}).get(candidate.cam_id)
        if frame is None:
            deferred.append(candidate)
            continue
        mb_keys = _proposal_mb_keys(
            candidate.orig_bbox,
            frame_w=int(frame.shape[1]),
            frame_h=int(frame.shape[0]),
            frame_id=candidate.frame_id,
            cam_id=candidate.cam_id,
            mb_size=mb_size,
        )
        new_keys = [key for key in mb_keys if key not in selected_mbs]
        if not mb_keys:
            deferred.append(candidate)
            continue
        if len(selected_mbs) + len(new_keys) > capacity_mbs:
            deferred.append(candidate)
            continue
        selected.append(candidate)
        for key in mb_keys:
            cell = selected_mbs.get(key)
            if cell is None:
                selected_mbs[key] = MBCell(
                    key=key,
                    importance=float(candidate.importance),
                    source_candidates={candidate.cluster_id},
                )
            else:
                cell.importance = max(float(cell.importance), float(candidate.importance))
                cell.source_candidates.add(candidate.cluster_id)
    return selected, deferred, selected_mbs


def _proposal_mb_keys(
    bbox: tuple[int, int, int, int],
    *,
    frame_w: int,
    frame_h: int,
    frame_id: int,
    cam_id: str,
    mb_size: int,
) -> list[MBKey]:
    x, y, w, h = bbox
    x1 = max(0, (int(x) // mb_size) * mb_size)
    y1 = max(0, (int(y) // mb_size) * mb_size)
    x2 = min(frame_w, ((int(x) + int(w) + mb_size - 1) // mb_size) * mb_size)
    y2 = min(frame_h, ((int(y) + int(h) + mb_size - 1) // mb_size) * mb_size)
    if x2 <= x1 or y2 <= y1:
        return []
    keys = []
    for my in range(y1 // mb_size, (y2 + mb_size - 1) // mb_size):
        for mx in range(x1 // mb_size, (x2 + mb_size - 1) // mb_size):
            keys.append(MBKey(frame_id=int(frame_id), cam_id=cam_id, mx=int(mx), my=int(my)))
    return keys


def _region_boxes_from_mbs(
    selected_mbs: dict[MBKey, MBCell],
    *,
    frames: dict[int, dict[str, np.ndarray]],
    mb_size: int,
) -> list[RegionBox]:
    grouped: dict[tuple[int, str], set[tuple[int, int]]] = defaultdict(set)
    for key in selected_mbs:
        grouped[(key.frame_id, key.cam_id)].add((key.mx, key.my))

    regions: list[RegionBox] = []
    for (frame_id, cam_id), coords in sorted(grouped.items()):
        frame = frames.get(frame_id, {}).get(cam_id)
        if frame is None:
            continue
        frame_h, frame_w = int(frame.shape[0]), int(frame.shape[1])
        remaining = set(coords)
        component_idx = 0
        while remaining:
            seed = remaining.pop()
            queue: deque[tuple[int, int]] = deque([seed])
            component = [seed]
            while queue:
                cx, cy = queue.popleft()
                for neighbor in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                    if neighbor not in remaining:
                        continue
                    remaining.remove(neighbor)
                    queue.append(neighbor)
                    component.append(neighbor)
            region_id = f"f{frame_id:06d}_{cam_id}_mbregion{component_idx:04d}"
            regions.extend(
                _partition_component(
                    region_id=region_id,
                    frame_id=frame_id,
                    cam_id=cam_id,
                    component=component,
                    selected_mbs=selected_mbs,
                    frame_w=frame_w,
                    frame_h=frame_h,
                    mb_size=mb_size,
                )
            )
            component_idx += 1
    return regions


def _partition_component(
    *,
    region_id: str,
    frame_id: int,
    cam_id: str,
    component: list[tuple[int, int]],
    selected_mbs: dict[MBKey, MBCell],
    frame_w: int,
    frame_h: int,
    mb_size: int,
) -> list[RegionBox]:
    min_mx = min(mx for mx, _ in component)
    max_mx = max(mx for mx, _ in component)
    min_my = min(my for _, my in component)
    max_my = max(my for _, my in component)
    x1 = min(frame_w, min_mx * mb_size)
    y1 = min(frame_h, min_my * mb_size)
    x2 = min(frame_w, (max_mx + 1) * mb_size)
    y2 = min(frame_h, (max_my + 1) * mb_size)
    if x2 <= x1 or y2 <= y1:
        return []

    boxes: list[RegionBox] = []
    part_idx = 0
    for py1 in range(y1, y2, int(race_core.BIN_H)):
        for px1 in range(x1, x2, int(race_core.BIN_W)):
            px2 = min(x2, px1 + int(race_core.BIN_W))
            py2 = min(y2, py1 + int(race_core.BIN_H))
            part_cells = [
                (mx, my)
                for mx, my in component
                if px1 <= mx * mb_size < px2 and py1 <= my * mb_size < py2
            ]
            if not part_cells:
                continue
            importance_sum = 0.0
            candidate_ids: set[str] = set()
            for mx, my in part_cells:
                cell = selected_mbs[MBKey(frame_id=frame_id, cam_id=cam_id, mx=mx, my=my)]
                importance_sum += float(cell.importance)
                candidate_ids.update(cell.source_candidates)
            boxes.append(
                RegionBox(
                    region_id=f"{region_id}_p{part_idx:02d}",
                    frame_id=frame_id,
                    cam_id=cam_id,
                    bbox=(int(px1), int(py1), int(px2 - px1), int(py2 - py1)),
                    mb_count=len(part_cells),
                    importance_sum=importance_sum,
                    candidate_ids=candidate_ids,
                )
            )
            part_idx += 1
    return boxes


def _pack_region_boxes(
    region_boxes: list[RegionBox],
    *,
    sr_batch_size: int,
) -> tuple[list[Any], list[PlacementEntry], list[RegionBox]]:
    if not region_boxes:
        return [], [], []

    bins = [race_core.Bin(int(race_core.BIN_W), int(race_core.BIN_H)) for _ in range(int(sr_batch_size))]
    placements: list[PlacementEntry] = []
    deferred: list[RegionBox] = []
    queue = sorted(
        region_boxes,
        key=lambda box: (
            -float(box.importance),
            -(box.w * box.h),
            box.frame_id,
            box.cam_id,
            box.region_id,
        ),
    )
    for region in queue:
        best = _find_region_placement(bins, region.w, region.h)
        if best is None:
            deferred.append(region)
            continue
        bin_idx, bx, by, bw, bh, rotated = best
        bins[bin_idx].place(None, bx, by, bw, bh)
        placements.append(
            PlacementEntry(
                cluster_id=region.region_id,
                cam_id=region.cam_id,
                frame_id=region.frame_id,
                bin_idx=bin_idx,
                bx=bx,
                by=by,
                bw=bw,
                bh=bh,
                orig_bbox=region.bbox,
                orig_w=region.w,
                orig_h=region.h,
                importance=float(region.importance),
                metadata={
                    "baseline": "regenhance_static",
                    "mb_count": int(region.mb_count),
                    "mb_importance_sum": float(region.importance_sum),
                    "mb_importance_avg": float(region.importance),
                    "candidate_ids": sorted(region.candidate_ids),
                    "rotated": bool(rotated),
                },
            )
        )
    return bins, placements, deferred


def _find_region_placement(
    bins: list[Any],
    width: int,
    height: int,
) -> tuple[int, int, int, int, int, bool] | None:
    best: tuple[int, int, int, int, int, bool] | None = None
    best_cost: tuple[float, float, float, int, int, int, int] | None = None
    for bin_idx, current_bin in enumerate(bins):
        for rx, ry, rw, rh in current_bin.free:
            orientations = [(int(width), int(height), False)]
            if width != height:
                orientations.append((int(height), int(width), True))
            for ow, oh, rotated in orientations:
                if not current_bin.fits(ow, oh, rw, rh):
                    continue
                cost = current_bin.placement_cost(ow, oh, rx, ry, rw, rh)
                sortable_cost = (*cost, bin_idx, int(rotated))
                if best_cost is None or sortable_cost < best_cost:
                    best = (bin_idx, rx, ry, ow, oh, rotated)
                    best_cost = sortable_cost
    return best
