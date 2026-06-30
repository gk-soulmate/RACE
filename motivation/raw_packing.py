from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "raw": "#b45309",
    "compact": "#1d4ed8",
    "useful": "#166534",
    "wasted": "#d4d4d4",
    "grid": "#d6d3d1",
    "text": "#1c1917",
}

FIG_SINGLE = (3.5, 2.5)
FONT_LABEL = 12
FONT_TICK = 8
FONT_LEGEND = 8
FONT_ANNOT = 8
LINE_WIDTH = 1.4


@dataclass
class GOPMetrics:
    gop_index: int
    object_count: int
    active_frames: int
    useful_pixels: float
    raw_canvas_pixels: float
    raw_wasted_pixels: float
    raw_fill_ratio: float
    raw_pad_seconds: float
    raw_infer_seconds: float
    raw_sr_seconds: float
    raw_plan: list[int]
    compact_canvas_pixels: float
    compact_wasted_pixels: float
    compact_fill_ratio: float
    compact_sr_seconds: float


def _race_parent() -> Path:
    # Script lives in RACE/motivation. Import path must be the parent of RACE.
    return Path(__file__).resolve().parents[2]


def load_runtime_stats(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Expected runtime_stats.json to contain a list, got {type(payload).__name__}")
    return payload


def select_gops(
    stats: list[dict[str, Any]],
    *,
    start_gop: int | None,
    end_gop: int | None,
    tail_gops: int | None,
    max_gops: int | None,
) -> list[dict[str, Any]]:
    selected = []
    for summary in stats:
        gop_index = int(summary.get("gop_index", -1))
        if start_gop is not None and gop_index < start_gop:
            continue
        if end_gop is not None and gop_index > end_gop:
            continue
        selected.append(summary)
    if tail_gops is not None and tail_gops > 0:
        selected = selected[-tail_gops:]
    if max_gops is not None and max_gops > 0:
        selected = selected[:max_gops]
    return selected


def infer_engine_map(sr_model_path: Path, max_batch: int) -> dict[int, Path]:
    match = re.match(r"^(?P<prefix>.+)_b(?P<batch>\d+)(?P<suffix>\.engine)$", sr_model_path.name)
    if match:
        prefix = match.group("prefix")
        suffix = match.group("suffix")
        return {
            batch_size: sr_model_path.parent / f"{prefix}_b{batch_size}{suffix}"
            for batch_size in range(1, max_batch + 1)
        }
    return {
        batch_size: sr_model_path.parent / f"EDSR_256_b{batch_size}.engine"
        for batch_size in range(1, max_batch + 1)
    }


class MultiBatchSRRunner:
    def __init__(self, engine_map: dict[int, Path], cfx: Any):
        sys.path.insert(0, str(_race_parent()))
        try:
            from RACE.sr_model.sr_batch_infer import SRBatchInfer
        except ModuleNotFoundError:
            from RACE.sr_infer import SRBatchInfer

        self.runners = {}
        for batch_size, engine_path in sorted(engine_map.items()):
            if not engine_path.exists():
                raise FileNotFoundError(f"Missing SR engine for batch={batch_size}: {engine_path}")

            class Args:
                sr_model_path = str(engine_path)

            self.runners[int(batch_size)] = SRBatchInfer(Args(), cfx)

    def inference(self, batch: Any) -> Any:
        batch_size = int(batch.shape[0])
        if batch_size not in self.runners:
            raise RuntimeError(f"No SR engine for batch={batch_size}; available={sorted(self.runners)}")
        return self.runners[batch_size].inference(batch)

    def close(self) -> None:
        for runner in self.runners.values():
            runner.close()
        self.runners.clear()


def make_plan(count: int, batch_size: int) -> list[int]:
    plan = []
    remaining = int(count)
    while remaining > 0:
        current = min(int(batch_size), remaining)
        plan.append(current)
        remaining -= current
    return plan


def run_raw_sr_times(
    selected: list[dict[str, Any]],
    *,
    sr_model_path: Path,
    batch_size: int,
    bin_width: int,
    bin_height: int,
    device_id: int,
    warmup: int,
) -> dict[int, dict[str, Any]]:
    import pycuda.driver as cuda
    import torch

    cuda.init()
    torch.cuda.set_device(device_id)
    try:
        cuda.Context.pop()
    except Exception:
        pass
    cfx = cuda.Device(device_id).make_context()
    runner = MultiBatchSRRunner(infer_engine_map(sr_model_path, batch_size), cfx)
    timings: dict[int, dict[str, Any]] = {}

    try:
        for _ in range(max(0, int(warmup))):
            batch = torch.zeros((min(batch_size, 8), 3, bin_height, bin_width), device="cuda", dtype=torch.float32)
            torch.cuda.synchronize()
            _ = runner.inference(batch)
            del batch

        for summary in selected:
            gop_index = int(summary.get("gop_index", -1))
            object_count = int(summary.get("num_placements", summary.get("placed_candidate_count", 0)))
            pad_seconds = 0.0
            infer_seconds = 0.0
            plan = make_plan(object_count, batch_size)
            for current in plan:
                pad_started = time.perf_counter()
                # Raw proposal baseline: each object owns one black 256x256 SR
                # canvas. Pixel values are intentionally black because TRT SR
                # latency is shape-driven; this isolates packing/canvas effects.
                batch = torch.zeros((current, 3, bin_height, bin_width), device="cuda", dtype=torch.float32)
                torch.cuda.synchronize()
                pad_seconds += time.perf_counter() - pad_started

                infer_started = time.perf_counter()
                _ = runner.inference(batch)
                infer_seconds += time.perf_counter() - infer_started
                del batch
            timings[gop_index] = {
                "raw_pad_seconds": pad_seconds,
                "raw_infer_seconds": infer_seconds,
                "raw_sr_seconds": pad_seconds + infer_seconds,
                "raw_plan": plan,
            }
    finally:
        try:
            runner.close()
        finally:
            try:
                cuda.Context.synchronize()
            except Exception:
                pass
            cfx.pop()
    return timings


def build_metrics(
    selected: list[dict[str, Any]],
    raw_timings: dict[int, dict[str, Any]],
    *,
    raw_bin_width: int,
    raw_bin_height: int,
) -> list[GOPMetrics]:
    rows = []
    raw_bin_area = float(raw_bin_width * raw_bin_height)
    for summary in selected:
        gop_index = int(summary.get("gop_index", -1))
        object_count = int(summary.get("num_placements", summary.get("placed_candidate_count", 0)))
        useful_pixels = float(summary.get("placed_pixels", summary.get("placed_candidate_area", 0.0)))
        raw_canvas = float(object_count) * raw_bin_area
        compact_canvas = float(summary.get("sr_canvas_pixels", 0.0))
        raw_timing = raw_timings.get(gop_index, {})
        raw_wasted = raw_canvas - useful_pixels
        compact_wasted = compact_canvas - useful_pixels
        rows.append(
            GOPMetrics(
                gop_index=gop_index,
                object_count=object_count,
                active_frames=len(summary.get("active_frame_ids") or summary.get("frame_ids") or []),
                useful_pixels=useful_pixels,
                raw_canvas_pixels=raw_canvas,
                raw_wasted_pixels=raw_wasted,
                raw_fill_ratio=useful_pixels / raw_canvas if raw_canvas > 0 else 0.0,
                raw_pad_seconds=float(raw_timing.get("raw_pad_seconds", 0.0)),
                raw_infer_seconds=float(raw_timing.get("raw_infer_seconds", 0.0)),
                raw_sr_seconds=float(raw_timing.get("raw_sr_seconds", 0.0)),
                raw_plan=list(raw_timing.get("raw_plan", [])),
                compact_canvas_pixels=compact_canvas,
                compact_wasted_pixels=compact_wasted,
                compact_fill_ratio=useful_pixels / compact_canvas if compact_canvas > 0 else 0.0,
                compact_sr_seconds=float(summary.get("sr_seconds", 0.0)),
            )
        )
    return rows


def write_metrics_csv(path: Path, rows: list[GOPMetrics]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([field for field in GOPMetrics.__dataclass_fields__])
        for row in rows:
            writer.writerow([getattr(row, field) for field in GOPMetrics.__dataclass_fields__])


def load_metrics_csv(path: Path) -> list[GOPMetrics]:
    rows: list[GOPMetrics] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for record in reader:
            raw_plan_text = record.get("raw_plan", "[]")
            try:
                raw_plan = json.loads(raw_plan_text)
            except json.JSONDecodeError:
                raw_plan = []
            rows.append(
                GOPMetrics(
                    gop_index=int(record["gop_index"]),
                    object_count=int(record["object_count"]),
                    active_frames=int(record["active_frames"]),
                    useful_pixels=float(record["useful_pixels"]),
                    raw_canvas_pixels=float(record["raw_canvas_pixels"]),
                    raw_wasted_pixels=float(record["raw_wasted_pixels"]),
                    raw_fill_ratio=float(record["raw_fill_ratio"]),
                    raw_pad_seconds=float(record["raw_pad_seconds"]),
                    raw_infer_seconds=float(record["raw_infer_seconds"]),
                    raw_sr_seconds=float(record["raw_sr_seconds"]),
                    raw_plan=[int(item) for item in raw_plan],
                    compact_canvas_pixels=float(record["compact_canvas_pixels"]),
                    compact_wasted_pixels=float(record["compact_wasted_pixels"]),
                    compact_fill_ratio=float(record["compact_fill_ratio"]),
                    compact_sr_seconds=float(record["compact_sr_seconds"]),
                )
            )
    return rows


def write_summary_json(path: Path, rows: list[GOPMetrics]) -> dict[str, Any]:
    raw_useful = sum(row.useful_pixels for row in rows)
    raw_canvas = sum(row.raw_canvas_pixels for row in rows)
    compact_useful = sum(row.useful_pixels for row in rows)
    compact_canvas = sum(row.compact_canvas_pixels for row in rows)
    summary = {
        "gops": len(rows),
        "objects": sum(row.object_count for row in rows),
        "raw": {
            "canvas_pixels": raw_canvas,
            "useful_pixels": raw_useful,
            "wasted_pixels": raw_canvas - raw_useful,
            "fill_ratio": raw_useful / raw_canvas if raw_canvas > 0 else 0.0,
            "sr_seconds_sum": sum(row.raw_sr_seconds for row in rows),
            "sr_seconds_median": float(np.median([row.raw_sr_seconds for row in rows])) if rows else 0.0,
        },
        "compact": {
            "canvas_pixels": compact_canvas,
            "useful_pixels": compact_useful,
            "wasted_pixels": compact_canvas - compact_useful,
            "fill_ratio": compact_useful / compact_canvas if compact_canvas > 0 else 0.0,
            "sr_seconds_sum": sum(row.compact_sr_seconds for row in rows),
            "sr_seconds_median": float(np.median([row.compact_sr_seconds for row in rows])) if rows else 0.0,
        },
    }
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _save_figure(fig: plt.Figure, path_prefix: Path, *, tight: bool = False) -> None:
    save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.02} if tight else {}
    fig.savefig(path_prefix.with_suffix(".png"), dpi=300, **save_kwargs)
    fig.savefig(path_prefix.with_suffix(".pdf"), **save_kwargs)
    plt.close(fig)


def save_canvas_figure(path_prefix: Path, rows: list[GOPMetrics], summary: dict[str, Any]) -> None:
    methods = ["Raw proposal", "Compact packing"]
    canvas = np.asarray(
        [
            float(summary["raw"]["canvas_pixels"]),
            float(summary["compact"]["canvas_pixels"]),
        ],
        dtype=np.float64,
    )
    useful = np.asarray(
        [
            float(summary["raw"]["useful_pixels"]),
            float(summary["compact"]["useful_pixels"]),
        ],
        dtype=np.float64,
    )
    useful_pct = np.divide(useful, canvas, out=np.zeros_like(useful), where=canvas > 0.0) * 100.0
    wasted_pct = 100.0 - useful_pct
    fill = [
        float(summary["raw"]["fill_ratio"]),
        float(summary["compact"]["fill_ratio"]),
    ]

    fig, ax = plt.subplots(figsize=FIG_SINGLE)
    y = np.arange(len(methods))
    ax.barh(y, useful_pct, height=0.46, color="steelblue", hatch="xx", label="Object pixels")
    ax.barh(y, wasted_pct, height=0.46, left=useful_pct, color="#c8752a", hatch="++", label="Wasted SR pixels")
    ax.set_yticks(y)
    ax.set_yticklabels(["Raw\nproposal", "Compact\npacking"])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_xlabel("Percentage of SR pixels(%)", fontsize=FONT_LABEL)
    ax.grid(True, axis="x", alpha=0.3, linewidth=0.6)
    ax.set_axisbelow(True)
    for idx, ratio in enumerate(fill):
        if useful_pct[idx] > 12:
            ax.text(
                useful_pct[idx] * 0.5,
                idx,
                f"{ratio * 100:.1f}% useful",
                ha="center",
                va="center",
                color="white",
                fontsize=FONT_ANNOT,
                fontweight="bold",
            )
        else:
            ax.text(
                useful_pct[idx] + 1.2,
                idx,
                f"{wasted_pct[idx]:.1f}% waste",
                ha="left",
                va="center",
                color="white",
                fontsize=FONT_ANNOT,
                fontweight="bold",
            )
    ax.text(98.8, 0.34, f"total={_format_pixels_m(canvas[0])}", ha="right", va="center", fontsize=FONT_ANNOT)
    ax.text(98.8, 0.66, f"total={_format_pixels_m(canvas[1])}", ha="right", va="center", fontsize=FONT_ANNOT)
    ax.tick_params(axis="both", labelsize=FONT_TICK, direction="in")
    ax.legend(
        frameon=False,
        fontsize=FONT_LEGEND,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=2,
        handlelength=1.0,
        handletextpad=0.25,
        columnspacing=0.45,
        borderaxespad=0.0,
    )
    fig.tight_layout(pad=0.35)
    _save_figure(fig, path_prefix, tight=True)


def _quartile_error(values: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64) * 1000.0
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    q25, median, q75 = np.percentile(arr, [25, 50, 75])
    return float(median), float(median - q25), float(q75 - median)


def save_sr_time_figure(path_prefix: Path, rows: list[GOPMetrics]) -> None:
    methods = ["Raw proposal", "Compact packing"]
    raw_times = np.asarray([row.raw_sr_seconds for row in rows], dtype=np.float64) * 1000.0
    compact_times = np.asarray([row.compact_sr_seconds for row in rows], dtype=np.float64) * 1000.0
    raw_sum = float(sum(row.raw_sr_seconds for row in rows))
    compact_sum = float(sum(row.compact_sr_seconds for row in rows))
    sr_speedup = raw_sum / compact_sum if compact_sum > 0.0 else 0.0

    fig, ax = plt.subplots(figsize=FIG_SINGLE)
    x = np.arange(len(methods))
    box = ax.boxplot(
        [raw_times, compact_times],
        positions=x,
        widths=0.5,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "white", "linewidth": LINE_WIDTH},
        boxprops={"linewidth": 1.0},
        whiskerprops={"linewidth": 1.0},
        capprops={"linewidth": 1.0},
    )
    for patch, color in zip(box["boxes"], [PALETTE["raw"], PALETTE["compact"]]):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)

    rng = np.random.default_rng(7)
    for idx, (values, color) in enumerate([(raw_times, PALETTE["raw"]), (compact_times, PALETTE["compact"])]):
        if values.size == 0:
            continue
        jitter = rng.normal(0.0, 0.035, size=values.size)
        ax.scatter(
            np.full(values.size, idx) + jitter,
            values,
            s=8,
            color=color,
            alpha=0.22,
            edgecolors="none",
            rasterized=True,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["Raw\nproposal", "Compact\npacking"])
    ax.set_ylabel("SR time per GOP (ms)", fontsize=FONT_LABEL)
    ax.grid(True, axis="y", alpha=0.3, linewidth=0.6)
    ax.set_axisbelow(True)
    y_top = max(np.percentile(raw_times, 98), np.percentile(compact_times, 98)) if raw_times.size and compact_times.size else 1.0
    ax.set_ylim(bottom=0, top=y_top * 1.25)
    annotation_y = min(y_top * 0.62, ax.get_ylim()[1] * 0.62)
    ax.annotate(
        f"{sr_speedup:.1f}x lower SR time\n{_format_time_s(raw_sum)} -> {_format_time_s(compact_sum)}",
        xy=(0.32, float(np.percentile(raw_times, 20)) if raw_times.size else 0.0),
        xytext=(1.43, annotation_y),
        ha="right",
        va="center",
        fontsize=FONT_ANNOT,
        color="black",
        arrowprops=dict(arrowstyle="->", color="black", lw=0.8),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="black", linewidth=0.7),
    )
    ax.tick_params(axis="both", labelsize=FONT_TICK, direction="in")
    fig.tight_layout(pad=0.35)
    _save_figure(fig, path_prefix, tight=True)


def _format_pixels_m(value: float) -> str:
    return f"{value / 1e6:.1f}M"


def _format_time_s(value: float) -> str:
    return f"{value:.2f}s"


def save_combined_figure(path_prefix: Path, rows: list[GOPMetrics], summary: dict[str, Any]) -> None:
    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.labelsize": 18,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
        }
    )
    methods = ["Raw proposal", "Compact packing"]
    y = np.arange(len(methods))
    x = np.arange(len(methods))

    canvas = np.asarray(
        [
            float(summary["raw"]["canvas_pixels"]),
            float(summary["compact"]["canvas_pixels"]),
        ],
        dtype=np.float64,
    )
    useful = np.asarray(
        [
            float(summary["raw"]["useful_pixels"]),
            float(summary["compact"]["useful_pixels"]),
        ],
        dtype=np.float64,
    )
    useful_pct = np.divide(useful, canvas, out=np.zeros_like(useful), where=canvas > 0.0) * 100.0
    wasted_pct = 100.0 - useful_pct
    fill = [
        float(summary["raw"]["fill_ratio"]),
        float(summary["compact"]["fill_ratio"]),
    ]

    raw_times = np.asarray([row.raw_sr_seconds for row in rows], dtype=np.float64) * 1000.0
    compact_times = np.asarray([row.compact_sr_seconds for row in rows], dtype=np.float64) * 1000.0
    raw_sum = float(summary["raw"]["sr_seconds_sum"])
    compact_sum = float(summary["compact"]["sr_seconds_sum"])
    sr_speedup = raw_sum / compact_sum if compact_sum > 0.0 else 0.0

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.6, 3.75),
        gridspec_kw={"width_ratios": [1.05, 1.0]},
    )
    fig.patch.set_facecolor("white")

    ax = axes[0]
    ax.barh(y, useful_pct, height=0.46, color="steelblue", label="Object pixels")
    ax.barh(y, wasted_pct, height=0.46, left=useful_pct, color=PALETTE["wasted"], label="Wasted SR pixels")
    ax.set_yticks(y)
    ax.set_yticklabels(["Raw\nproposal", "Compact\npacking"])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_ylim(1.55, -0.55)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_xlabel("Percentage of SR pixels(%)")
    ax.grid(True, axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    for idx, ratio in enumerate(fill):
        if useful_pct[idx] > 12:
            ax.text(
                useful_pct[idx] * 0.5,
                idx,
                f"{ratio * 100:.1f}% useful",
                ha="center",
                va="center",
                color="white",
                fontsize=14,
                fontweight="bold",
            )
        else:
            ax.text(
                useful_pct[idx] + 1.2,
                idx,
                f"{ratio * 100:.1f}% useful",
                ha="left",
                va="center",
                color=PALETTE["text"],
                fontsize=14,
                fontweight="bold",
            )
    ax.text(
        98.8,
        -0.34,
        f"total={_format_pixels_m(canvas[0])}",
        ha="right",
        va="center",
        color=PALETTE["text"],
        fontsize=14,
    )
    ax.text(
        98.8,
        0.66,
        f"total={_format_pixels_m(canvas[1])}",
        ha="right",
        va="center",
        color=PALETTE["text"],
        fontsize=14,
    )
    ax.text(
        0.5,
        -0.34,
        "(a) Bin utilization",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=18,
    )
    ax.legend(
        frameon=False,
        fontsize=14,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=2,
        handlelength=1.0,
        handletextpad=0.25,
        columnspacing=0.45,
        borderaxespad=0.0,
    )

    ax = axes[1]
    box = ax.boxplot(
        [raw_times, compact_times],
        positions=x,
        widths=0.5,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "white", "linewidth": 1.5},
        boxprops={"linewidth": 1.0},
        whiskerprops={"linewidth": 1.0},
        capprops={"linewidth": 1.0},
    )
    for patch, color in zip(box["boxes"], [PALETTE["raw"], PALETTE["compact"]]):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)

    # Draw deterministic light jitter so the distribution remains visible but
    # does not dominate the figure.
    rng = np.random.default_rng(7)
    for idx, (values, color) in enumerate([(raw_times, PALETTE["raw"]), (compact_times, PALETTE["compact"])]):
        if values.size == 0:
            continue
        jitter = rng.normal(0.0, 0.035, size=values.size)
        ax.scatter(
            np.full(values.size, idx) + jitter,
            values,
            s=8,
            color=color,
            alpha=0.22,
            edgecolors="none",
            rasterized=True,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("SR time per GOP (ms)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    y_top = max(np.percentile(raw_times, 98), np.percentile(compact_times, 98)) if raw_times.size and compact_times.size else 1.0
    ax.set_ylim(bottom=0, top=y_top * 1.25)
    annotation_y = min(y_top * 0.62, ax.get_ylim()[1] * 0.62)
    ax.annotate(
        f"{sr_speedup:.1f}x lower SR time\n{_format_time_s(raw_sum)} -> {_format_time_s(compact_sum)}",
        xy=(0.32, float(np.percentile(raw_times, 20)) if raw_times.size else 0.0),
        xytext=(1.43, annotation_y),
        ha="right",
        va="center",
        fontsize=14,
        color="black",
        arrowprops=dict(arrowstyle="->", color="black", lw=1.5),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="black", linewidth=1.0),
    )
    ax.text(
        0.5,
        -0.34,
        "(b) Measured SR latency",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=18,
    )

    for current_ax in axes:
        current_ax.tick_params(axis="both", labelsize=14, direction="in")

    fig.subplots_adjust(left=0.115, right=0.995, top=0.91, bottom=0.25, wspace=0.34)
    _save_figure(fig, path_prefix, tight=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate motivation figures comparing raw proposal SR against compact packing."
    )
    parser.add_argument("--compact-stats", required=True, type=Path, help="Path to RACE output runtime_stats.json.")
    parser.add_argument("--sr-model", required=True, type=Path, help="Path to EDSR_256_b8.engine or sibling SR engine.")
    parser.add_argument("--output-dir", default=Path("motivation/raw_vs_packing_out"), type=Path)
    parser.add_argument("--batch-size", type=int, default=8, help="Raw proposal SR batch size.")
    parser.add_argument("--raw-bin-width", type=int, default=256)
    parser.add_argument("--raw-bin-height", type=int, default=256)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--start-gop", type=int, default=None)
    parser.add_argument("--end-gop", type=int, default=None)
    parser.add_argument("--tail-gops", type=int, default=None)
    parser.add_argument("--max-gops", type=int, default=None)
    parser.add_argument(
        "--from-metrics",
        type=Path,
        default=None,
        help="Reuse an existing raw_vs_packing_metrics.csv and only regenerate figures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.from_metrics is not None:
        rows = load_metrics_csv(args.from_metrics)
    else:
        stats = load_runtime_stats(args.compact_stats)
        selected = select_gops(
            stats,
            start_gop=args.start_gop,
            end_gop=args.end_gop,
            tail_gops=args.tail_gops,
            max_gops=args.max_gops,
        )
        if not selected:
            raise RuntimeError("No GOP summaries selected from compact stats.")

        raw_timings = run_raw_sr_times(
            selected,
            sr_model_path=args.sr_model,
            batch_size=args.batch_size,
            bin_width=args.raw_bin_width,
            bin_height=args.raw_bin_height,
            device_id=args.device,
            warmup=args.warmup,
        )
        rows = build_metrics(
            selected,
            raw_timings,
            raw_bin_width=args.raw_bin_width,
            raw_bin_height=args.raw_bin_height,
        )
        write_metrics_csv(args.output_dir / "raw_vs_packing_metrics.csv", rows)

    summary = write_summary_json(args.output_dir / "raw_vs_packing_summary.json", rows)
    save_canvas_figure(args.output_dir / "bin_utilization", rows, summary)
    save_sr_time_figure(args.output_dir / "measured_sr_latency", rows)
    print(
        "[Raw vs Packing] "
        f"gops={summary['gops']} objects={summary['objects']} "
        f"raw_fill={summary['raw']['fill_ratio']:.2%} "
        f"compact_fill={summary['compact']['fill_ratio']:.2%} "
        f"raw_sr_sum={summary['raw']['sr_seconds_sum'] * 1000.0:.3f}ms "
        f"compact_sr_sum={summary['compact']['sr_seconds_sum'] * 1000.0:.3f}ms "
        f"out={args.output_dir}"
    )


if __name__ == "__main__":
    main()
