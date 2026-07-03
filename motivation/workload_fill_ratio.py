from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FIG_SINGLE = (3.5, 2.5)
FONT_LABEL = 12
FONT_TICK = 8
FONT_LEGEND = 8
FONT_ANNOT = 8
LINE_WIDTH = 1.4

METHODS = (
    ("regenhance", "Static strategy", "#c8752a", "xx"),
    ("race", "Dynamic strategy", "steelblue", "//"),
)


@dataclass(frozen=True)
class GOPPoint:
    method_key: str
    method_label: str
    gop_index: int
    raw_proposals: int
    total_camera_frames: int
    workload_density: float
    fill_ratio: float
    fill_ratio_raw: float
    fill_source: str
    clipped: bool
    opened_bins: int
    sr_canvas_pixels: int
    placed_pixels: float


def load_runtime_stats(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON list in {path}, got {type(payload).__name__}")
    return [row for row in payload if isinstance(row, dict)]


def infer_camera_count(row: dict[str, Any], default: int = 4) -> int:
    worker_stats = row.get("worker_stats_by_camera")
    if isinstance(worker_stats, dict) and worker_stats:
        return len(worker_stats)
    proposals = row.get("proposals")
    if isinstance(proposals, dict) and proposals:
        return len(proposals)
    return default


def infer_total_camera_frames(row: dict[str, Any]) -> int:
    frame_ids = row.get("active_frame_ids") or row.get("frame_ids") or []
    frame_count = len(frame_ids) if isinstance(frame_ids, list) else int(row.get("frames", 0) or 0)
    return max(1, frame_count * infer_camera_count(row))


def exact_fill_from_placements(row: dict[str, Any]) -> tuple[float | None, float]:
    placements = row.get("placement_snapshots")
    if not placements:
        return None, 0.0
    placed_area = 0.0
    for placement in placements:
        bbox = placement.get("bin_bbox") or []
        if len(bbox) >= 4:
            placed_area += max(0.0, float(bbox[2])) * max(0.0, float(bbox[3]))
    canvas = float(row.get("sr_canvas_pixels", 0) or 0)
    if canvas <= 0:
        return None, placed_area
    return placed_area / canvas, placed_area


def get_fill_ratio(row: dict[str, Any], *, clip: bool) -> tuple[float, float, str, bool, float]:
    exact, exact_pixels = exact_fill_from_placements(row)
    if exact is not None:
        raw = exact
        source = "placement_snapshots"
        placed_pixels = exact_pixels
    else:
        raw = float(row.get("fill_ratio", 0.0) or 0.0)
        source = "runtime_fill_ratio"
        placed_pixels = float(row.get("placed_pixels", row.get("placed_candidate_area", 0.0)) or 0.0)
    clipped = bool(clip and raw > 1.0)
    value = min(raw, 1.0) if clip else raw
    return value, raw, source, clipped, placed_pixels


def collect_points(
    path: Path,
    *,
    method_key: str,
    method_label: str,
    tail_gops: int | None,
    clip: bool,
) -> list[GOPPoint]:
    rows = load_runtime_stats(path)
    rows = [
        row for row in rows
        if int(row.get("raw_proposal_count", 0) or 0) > 0
        and int(row.get("sr_canvas_pixels", 0) or 0) > 0
    ]
    if tail_gops is not None and tail_gops > 0:
        rows = rows[-tail_gops:]

    points: list[GOPPoint] = []
    for row in rows:
        raw_props = int(row.get("raw_proposal_count", 0) or 0)
        total_camera_frames = infer_total_camera_frames(row)
        fill, raw_fill, source, clipped, placed_pixels = get_fill_ratio(row, clip=clip)
        points.append(
            GOPPoint(
                method_key=method_key,
                method_label=method_label,
                gop_index=int(row.get("gop_index", -1)),
                raw_proposals=raw_props,
                total_camera_frames=total_camera_frames,
                workload_density=raw_props / float(total_camera_frames),
                fill_ratio=fill,
                fill_ratio_raw=raw_fill,
                fill_source=source,
                clipped=clipped,
                opened_bins=int(row.get("opened_bin_count", 0) or 0),
                sr_canvas_pixels=int(row.get("sr_canvas_pixels", 0) or 0),
                placed_pixels=placed_pixels,
            )
        )
    return points


def density_groups(points: list[GOPPoint]) -> list[tuple[str, float, float]]:
    densities = np.array([point.workload_density for point in points], dtype=np.float64)
    if len(densities) == 0:
        raise ValueError("No valid GOP points found.")
    q1, q2 = np.quantile(densities, [1 / 3, 2 / 3])
    lo = float(np.min(densities))
    hi = float(np.max(densities))
    return [
        ("Low", lo, float(q1)),
        ("Medium", float(q1), float(q2)),
        ("High", float(q2), hi),
    ]


def in_group(value: float, group_index: int, groups: list[tuple[str, float, float]]) -> bool:
    _, lo, hi = groups[group_index]
    if group_index == 0:
        return value >= lo and value <= hi
    if group_index == len(groups) - 1:
        return value > lo and value <= hi
    return value > lo and value <= hi


def summarize(points: list[GOPPoint], groups: list[tuple[str, float, float]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for method_key, method_label, _, _ in METHODS:
        method_points = [point for point in points if point.method_key == method_key]
        for group_index, (group_name, lo, hi) in enumerate(groups):
            selected = [
                point for point in method_points
                if in_group(point.workload_density, group_index, groups)
            ]
            if not selected:
                continue
            fills = np.array([point.fill_ratio * 100.0 for point in selected], dtype=np.float64)
            densities = np.array([point.workload_density for point in selected], dtype=np.float64)
            rows.append(
                {
                    "method": method_label,
                    "density_group": group_name,
                    "density_min": lo,
                    "density_max": hi,
                    "gops": len(selected),
                    "mean_density": float(np.mean(densities)),
                    "mean_fill_ratio": float(np.mean(fills)),
                    "median_fill_ratio": float(np.median(fills)),
                    "p25_fill_ratio": float(np.percentile(fills, 25)),
                    "p75_fill_ratio": float(np.percentile(fills, 75)),
                    "mean_raw_proposals": float(np.mean([point.raw_proposals for point in selected])),
                    "mean_opened_bins": float(np.mean([point.opened_bins for point in selected])),
                    "clipped_gops": int(sum(point.clipped for point in selected)),
                    "fill_source": ",".join(sorted({point.fill_source for point in selected})),
                }
            )
    return rows


def write_per_gop(path: Path, points: list[GOPPoint]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(GOPPoint.__dataclass_fields__.keys()))
        writer.writeheader()
        for point in points:
            writer.writerow(point.__dict__)


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)


def plot_summary(path_prefix: Path, rows: list[dict[str, Any]], groups: list[tuple[str, float, float]]) -> None:
    fig, ax = plt.subplots(figsize=FIG_SINGLE)
    x = np.arange(len(groups), dtype=np.float64)
    width = 0.34
    offsets = {"regenhance": -width / 2, "race": width / 2}

    row_lookup = {(row["method"], row["density_group"]): row for row in rows}
    for method_key, method_label, color, hatch in METHODS:
        means = []
        lows = []
        highs = []
        for group_name, _, _ in groups:
            row = row_lookup.get((method_label, group_name))
            if row is None:
                means.append(0.0)
                lows.append(0.0)
                highs.append(0.0)
            else:
                means.append(float(row["mean_fill_ratio"]))
                lows.append(float(row["p25_fill_ratio"]))
                highs.append(float(row["p75_fill_ratio"]))
        xpos = x + offsets[method_key]
        ax.bar(
            xpos,
            means,
            width=width,
            color=color,
            alpha=0.85,
            edgecolor="black",
            linewidth=0.5,
            hatch=hatch,
            label=method_label,
        )
        ax.vlines(xpos, lows, highs, color="black", linewidth=0.8)

    labels = [
        f"{name}\n({lo:.1f}-{hi:.1f})"
        for name, lo, hi in groups
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Workload density", fontsize=FONT_LABEL)
    ax.set_ylabel("Fill ratio (%)", fontsize=FONT_LABEL)
    ax.set_ylim(0, 105)
    ax.tick_params(axis="both", labelsize=FONT_TICK)
    ax.grid(True, axis="y", alpha=0.3, linewidth=0.6)
    ax.legend(loc="upper left", fontsize=FONT_LEGEND, frameon=True)
    fig.tight_layout(pad=0.3)
    for ext in ("png", "pdf"):
        output = path_prefix.with_suffix(f".{ext}")
        fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.02)
        print(f"[Workload Density] saved {output}")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot workload density vs SR-bin fill ratio.")
    parser.add_argument(
        "--race_stats",
        type=Path,
        default=Path("output_runtime_0614_race_latency/runtime_stats.json"),
    )
    parser.add_argument(
        "--regenhance_stats",
        type=Path,
        default=Path("output_runtime_0614_regenhance_latency/runtime_stats.json"),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("motivation/workload_density_out"),
    )
    parser.add_argument("--tail_gops", type=int, default=None)
    parser.add_argument(
        "--no_clip",
        action="store_true",
        help="Do not clip legacy runtime fill_ratio values above 100%.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    clip = not args.no_clip
    points = []
    points.extend(
        collect_points(
            args.race_stats,
            method_key="race",
            method_label="RACE",
            tail_gops=args.tail_gops,
            clip=clip,
        )
    )
    points.extend(
        collect_points(
            args.regenhance_stats,
            method_key="regenhance",
            method_label="RegenHance",
            tail_gops=args.tail_gops,
            clip=clip,
        )
    )

    groups = density_groups(points)
    summary_rows = summarize(points, groups)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_per_gop(args.output_dir / "workload_density_per_gop.csv", points)
    write_summary(args.output_dir / "workload_density_fill_ratio_summary.csv", summary_rows)
    plot_summary(args.output_dir / "workload_density_fill_ratio", summary_rows, groups)

    print("\n| Method | Density | GOPs | Fill mean | Fill p25-p75 | Mean props/cam-frame | Clipped |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for row in summary_rows:
        print(
            f"| {row['method']} | {row['density_group']} | {row['gops']} | "
            f"{row['mean_fill_ratio']:.1f}% | "
            f"{row['p25_fill_ratio']:.1f}-{row['p75_fill_ratio']:.1f}% | "
            f"{row['mean_density']:.2f} | {row['clipped_gops']} |"
        )


if __name__ == "__main__":
    main()
