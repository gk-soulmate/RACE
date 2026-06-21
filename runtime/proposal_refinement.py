from __future__ import annotations

from typing import Any

import cv2
import numpy as np


DEFAULT_PROPOSAL_CONFIG: dict[str, Any] = {
    "history": 500,
    "var_threshold": 60,
    "detect_shadows": False,
    "use_grayscale": True,
    "warmup_frames": 300,
    "warmup_learning_rate": 0.01,
    "detection_learning_rate": 0.001,
    "kernel_close_size": 7,
    "kernel_open_size": 3,
    "min_area": 200,
    "min_aspect_ratio": 0.2,
    "max_aspect_ratio": 5.0,
    "merge_iou": 0.1,
    "merge_gap_x": 12,
    "merge_voverlap": 0.7,
    "merge_bottom_dy": 12,
    "prior_use_q90": False,
    "prior_gamma_w": 1.6,
    "prior_gamma_h": 1.8,
    "prior_gamma_a": 2.0,
    "split_trigger_aspect": 1.8,
    "split_trigger_width": 100,
    "split_smooth_sigma": 1.5,
    "split_min_peak_dist_frac": 0.25,
    "split_min_peak_height_ratio": 0.5,
    "split_valley_beta": 0.6,
}


def consolidate_boxes(
    boxes: list[tuple[int, int, int, int]],
    cfg: dict[str, Any],
) -> list[tuple[int, int, int, int]]:
    """Merge fragmented foreground boxes that likely belong to one object."""

    if len(boxes) <= 1:
        return list(boxes)

    iou_t = cfg["merge_iou"]
    gap_t = cfg["merge_gap_x"]
    vov_t = cfg["merge_voverlap"]
    by_t = cfg["merge_bottom_dy"]

    def _pair_should_merge(
        a: tuple[int, int, int, int],
        b: tuple[int, int, int, int],
    ) -> bool:
        ax1, ay1, aw, ah = a
        bx1, by1, bw, bh = b
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh

        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        union = aw * ah + bw * bh - inter
        iou = inter / union if union > 0 else 0.0
        if iou > iou_t:
            return True

        gap_x = max(ax1, bx1) - min(ax2, bx2)
        v_inter = max(0, min(ay2, by2) - max(ay1, by1))
        v_ratio = v_inter / max(1, min(ah, bh))
        bottom_dy = abs(ay2 - by2)
        return gap_x < gap_t and v_ratio > vov_t and bottom_dy < by_t

    def _union(
        a: tuple[int, int, int, int],
        b: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int]:
        ax1, ay1, aw, ah = a
        bx1, by1, bw, bh = b
        x1 = min(ax1, bx1)
        y1 = min(ay1, by1)
        x2 = max(ax1 + aw, bx1 + bw)
        y2 = max(ay1 + ah, by1 + bh)
        return (x1, y1, x2 - x1, y2 - y1)

    cur = list(boxes)
    changed = True
    while changed:
        changed = False
        merged: list[tuple[int, int, int, int]] = []
        used = [False] * len(cur)
        for i, box_i in enumerate(cur):
            if used[i]:
                continue
            box = box_i
            for j in range(i + 1, len(cur)):
                if used[j]:
                    continue
                if _pair_should_merge(box, cur[j]):
                    box = _union(box, cur[j])
                    used[j] = True
                    changed = True
            merged.append(box)
            used[i] = True
        cur = merged
    return cur


def _check_split_trigger(
    box: tuple[int, int, int, int],
    cfg: dict[str, Any],
    prior: dict[str, Any] | None,
    axis: str,
) -> tuple[bool, str]:
    x, y, w, h = box
    if prior is not None:
        bin_size = prior["bin_size"]
        bi = int(min(prior["median_w"].shape[0] - 1, max(0, (y + h) // bin_size)))
        area = float(w * h)
        if cfg["prior_use_q90"]:
            width_ref = float(prior["q90_w"][bi])
            height_ref = float(prior["q90_h"][bi])
            area_ref = float(prior["q90_a"][bi])
        else:
            width_ref = float(cfg["prior_gamma_w"]) * float(prior["median_w"][bi])
            height_ref = float(cfg["prior_gamma_h"]) * float(prior["median_h"][bi])
            area_ref = float(cfg["prior_gamma_a"]) * float(prior["median_a"][bi])
        if axis == "h":
            if w > width_ref:
                return True, f"bi={bi} w={w}>{width_ref:.0f}"
            if area > area_ref:
                return True, f"bi={bi} a={area:.0f}>{area_ref:.0f}"
        else:
            if h > height_ref:
                return True, f"bi={bi} h={h}>{height_ref:.0f}"
            if area > area_ref:
                return True, f"bi={bi} a={area:.0f}>{area_ref:.0f}"
        return False, ""

    if axis == "h":
        aspect = w / float(h) if h > 0 else 0.0
        if aspect >= cfg["split_trigger_aspect"] or w >= cfg["split_trigger_width"]:
            return True, f"geom w={w} ar={aspect:.2f}"
    else:
        aspect = h / float(w) if w > 0 else 0.0
        if aspect >= cfg["split_trigger_aspect"] or h >= cfg["split_trigger_width"]:
            return True, f"geom h={h} ar={aspect:.2f}"
    return False, ""


def _try_split_axis(
    box: tuple[int, int, int, int],
    fg_mask: np.ndarray,
    cfg: dict[str, Any],
    axis: str,
    *,
    prior: dict[str, Any] | None = None,
    stats: dict[str, Any] | None = None,
    debug: dict[str, Any] | None = None,
) -> list[tuple[int, int, int, int]]:
    """Try one conservative projection split for a likely merged foreground blob."""

    x, y, w, h = box
    prefix = "h_" if axis == "h" else "v_"

    def _bump(key: str) -> None:
        if stats is not None:
            stats[prefix + key] = stats.get(prefix + key, 0) + 1

    _bump("seen")
    triggered, reason = _check_split_trigger(box, cfg, prior, axis)
    if not triggered:
        return [box]
    _bump("triggered")
    if stats is not None:
        stats["_last_trigger_" + axis] = reason
    if debug is not None:
        debug["axis"] = axis
        debug["box"] = box
        debug["trigger"] = reason

    img_h, img_w = fg_mask.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(img_w, x + w), min(img_h, y + h)
    if x2 - x1 < 8 or y2 - y1 < 4:
        _bump("abort_too_small")
        return [box]
    sub = fg_mask[y1:y2, x1:x2]
    if debug is not None:
        debug["sub"] = sub.copy()

    if axis == "h":
        proj = (sub > 0).sum(axis=0).astype(np.float32)
    else:
        proj = (sub > 0).sum(axis=1).astype(np.float32)

    sigma = float(cfg["split_smooth_sigma"])
    if sigma > 0:
        ksize = int(2 * round(3 * sigma) + 1)
        if ksize < 3:
            ksize = 3
        proj = cv2.GaussianBlur(proj.reshape(1, -1), (ksize, 1), sigma).flatten()

    n = len(proj)
    if n < 8:
        _bump("abort_too_small")
        if debug is not None:
            debug["proj"] = proj
            debug["abort"] = "too_small"
        return [box]

    min_dist = max(4, int(cfg["split_min_peak_dist_frac"] * n))
    p1 = int(np.argmax(proj))
    if proj[p1] <= 0:
        _bump("abort_no_peak")
        if debug is not None:
            debug["proj"] = proj
            debug["abort"] = "no_peak"
        return [box]
    masked = proj.copy()
    masked[max(0, p1 - min_dist): min(n, p1 + min_dist + 1)] = -1.0
    p2 = int(np.argmax(masked))
    if masked[p2] <= 0:
        _bump("abort_no_peak")
        if debug is not None:
            debug["proj"] = proj
            debug["peaks"] = (p1, None)
            debug["abort"] = "no_peak"
        return [box]
    if proj[p2] < cfg["split_min_peak_height_ratio"] * proj[p1]:
        _bump("abort_peak_height")
        if debug is not None:
            debug["proj"] = proj
            debug["peaks"] = (p1, p2)
            debug["abort"] = "peak_height"
        return [box]

    u1, u2 = sorted([p1, p2])
    if u2 - u1 < 4:
        _bump("abort_peaks_close")
        if debug is not None:
            debug["proj"] = proj
            debug["peaks"] = (u1, u2)
            debug["abort"] = "peaks_close"
        return [box]

    valley = u1 + int(np.argmin(proj[u1:u2 + 1]))
    valley_ratio = float(proj[valley]) / max(1e-6, float(min(proj[u1], proj[u2])))
    if valley_ratio >= cfg["split_valley_beta"]:
        _bump("abort_valley_shallow")
        if debug is not None:
            debug["proj"] = proj
            debug["peaks"] = (u1, u2)
            debug["valley"] = valley
            debug["valley_ratio"] = valley_ratio
            debug["abort"] = "valley_shallow"
        return [box]

    if axis == "h":
        sides = ((sub[:, :valley], 0, "x"), (sub[:, valley:], valley, "x"))
    else:
        sides = ((sub[:valley, :], 0, "y"), (sub[valley:, :], valley, "y"))

    out: list[tuple[int, int, int, int]] = []
    for sm, off, kind in sides:
        ys, xs = np.where(sm > 0)
        if len(xs) < max(20, cfg["min_area"] // 4):
            continue
        bx_min = int(xs.min())
        bx_max = int(xs.max()) + 1
        by_min = int(ys.min())
        by_max = int(ys.max()) + 1
        if kind == "x":
            bx_min += off
            bx_max += off
        else:
            by_min += off
            by_max += off
        out.append((x1 + bx_min, y1 + by_min, bx_max - bx_min, by_max - by_min))

    if debug is not None:
        debug["proj"] = proj
        debug["peaks"] = (u1, u2)
        debug["valley"] = valley
        debug["valley_ratio"] = valley_ratio
        debug["children"] = list(out)

    if len(out) < 2:
        _bump("abort_empty_side")
        if debug is not None:
            debug["abort"] = "empty_side"
        return [box]
    _bump("success")
    if debug is not None:
        debug["abort"] = None
    return out


def split_merged_blob(
    box: tuple[int, int, int, int],
    fg_mask: np.ndarray,
    cfg: dict[str, Any],
    *,
    prior: dict[str, Any] | None = None,
    stats: dict[str, Any] | None = None,
    allow: tuple[str, ...] = ("h", "v"),
    debug_list: list[dict[str, Any]] | None = None,
) -> list[tuple[tuple[int, int, int, int], str]]:
    """Conservatively split likely merged blobs into object-level candidates."""

    if not allow:
        return [(box, "normal")]

    order = [axis for axis in ("h", "v") if axis in allow]
    for axis in order:
        debug = {} if debug_list is not None else None
        children = _try_split_axis(box, fg_mask, cfg, axis, prior=prior, stats=stats, debug=debug)
        if debug is not None:
            debug_list.append(debug)
        if len(children) > 1:
            other = tuple(child_axis for child_axis in allow if child_axis != axis)
            results: list[tuple[tuple[int, int, int, int], str]] = []
            for child in children:
                for grandchild, tag in split_merged_blob(
                    child,
                    fg_mask,
                    cfg,
                    prior=prior,
                    stats=stats,
                    allow=other,
                    debug_list=debug_list,
                ):
                    results.append((grandchild, axis if tag == "normal" else axis + tag))
            return results

    return [(box, "normal")]
