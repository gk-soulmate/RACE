from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DYNAMIC_LABEL = "Dynamic plan"
STATIC_LABEL = "Static plan"
PLOT_COLORS = {
    "dynamic": "steelblue",
    "static": "#b45309",
    "grid": "#d6d3d1",
}

METRIC_LABELS = {
    "main_path_latency_ms": "Main-path latency (ms)",
    "ready_latency_ms": "Post-ready latency (ms)",
    "post_ready_latency_ms": "Post-ready latency (ms)",
    "frame_latency_ms": "Main-path latency (ms)",
    "wall_latency_ms": "Wall-clock latency (ms)",
    "logical_gop_latency_ms": "Logical GOP latency (ms)",
}

ALL_METRICS = ("main_path_latency_ms", "ready_latency_ms", "wall_latency_ms", "logical_gop_latency_ms")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_metric_values(path: Path, metric: str, tail_frames: int) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing frame latency CSV: {path}")

    rows: list[dict[str, str]] = []
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV: {path}")
        can_derive_logical = (
            metric == "logical_gop_latency_ms"
            and "gop_tail_wait_ms" in reader.fieldnames
            and "ready_latency_ms" in reader.fieldnames
        )
        legacy_logical = (
            metric == "logical_gop_latency_ms"
            and "frame_latency_ms" in reader.fieldnames
        )
        can_derive_main_path = (
            metric == "main_path_latency_ms"
            and "cpu_postprocess_ms" in reader.fieldnames
            and "ready_latency_ms" in reader.fieldnames
        )
        legacy_main_path = (
            metric == "main_path_latency_ms"
            and "frame_latency_ms" in reader.fieldnames
        )
        if (
            metric not in reader.fieldnames
            and not can_derive_logical
            and not legacy_logical
            and not can_derive_main_path
            and not legacy_main_path
        ):
            raise ValueError(f"Metric {metric!r} not found in {path}. Fields: {reader.fieldnames}")
        if "frame_id" not in reader.fieldnames:
            raise ValueError(f"frame_id column not found in {path}")
        rows.extend(reader)

    if not rows:
        return np.asarray([], dtype=np.float64)

    if tail_frames > 0:
        max_frame_id = max(int(float(row["frame_id"])) for row in rows)
        cutoff = max_frame_id - int(tail_frames) + 1
        rows = [row for row in rows if int(float(row["frame_id"])) >= cutoff]

    values = []
    for row in rows:
        if metric == "logical_gop_latency_ms" and metric not in row:
            if "gop_tail_wait_ms" in row and "main_path_latency_ms" in row:
                values.append(float(row["gop_tail_wait_ms"]) + float(row["main_path_latency_ms"]))
                continue
            if "gop_tail_wait_ms" in row and "cpu_postprocess_ms" in row and "ready_latency_ms" in row:
                values.append(float(row["gop_tail_wait_ms"]) + float(row["cpu_postprocess_ms"]) + float(row["ready_latency_ms"]))
                continue
            raw = row.get("frame_latency_ms", "")
        elif metric == "main_path_latency_ms" and metric not in row:
            if "cpu_postprocess_ms" in row and "ready_latency_ms" in row:
                values.append(float(row["cpu_postprocess_ms"]) + float(row["ready_latency_ms"]))
                continue
            raw = row.get("frame_latency_ms", "")
        else:
            raw = row.get(metric, "")
        if raw == "":
            continue
        values.append(float(raw))
    return np.asarray(values, dtype=np.float64)


def cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if values.size == 0:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)
    xs = np.sort(values)
    ys = np.arange(1, len(xs) + 1, dtype=np.float64) / float(len(xs))
    return xs, ys


def summarize(values: np.ndarray) -> dict[str, float | int]:
    if values.size == 0:
        return {
            "count": 0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "max_ms": 0.0,
        }
    return {
        "count": int(values.size),
        "mean_ms": float(np.mean(values)),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "max_ms": float(np.max(values)),
    }


def plot_latency_cdf(
    *,
    race_values: np.ndarray,
    regenhance_values: np.ndarray,
    metric: str,
    output_dir: Path,
    tail_frames: int,
    xlim: float | None = None,
) -> dict[str, dict[str, float | int]]:
    output_dir.mkdir(parents=True, exist_ok=True)

    race_summary = summarize(race_values)
    regenhance_summary = summarize(regenhance_values)
    race_x, race_y = cdf(race_values)
    regen_x, regen_y = cdf(regenhance_values)

    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.labelsize": 18,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
        }
    )
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    ax.plot(race_x, race_y, linewidth=3.0, color=PLOT_COLORS["dynamic"], label=DYNAMIC_LABEL)
    ax.plot(regen_x, regen_y, linewidth=3.0, color=PLOT_COLORS["static"], label=STATIC_LABEL)

    race_p95 = float(race_summary["p95_ms"])
    regen_p95 = float(regenhance_summary["p95_ms"])
    ax.axvline(race_p95, color=PLOT_COLORS["dynamic"], linestyle="--", linewidth=1.5, alpha=0.7)
    ax.axvline(regen_p95, color=PLOT_COLORS["static"], linestyle="--", linewidth=1.5, alpha=0.7)

    if race_p95 > 0.0 and regen_p95 > 0.0:
        ratio = regen_p95 / race_p95
        annotation = f"p95: {race_p95:.1f}ms -> {regen_p95:.1f}ms\n{ratio:.2f}x higher"
        ax.annotate(
            annotation,
            xy=(regen_p95, 0.95),
            xycoords="data",
            xytext=(0.825, 0.85),
            textcoords="axes fraction",
            ha="center",
            fontsize=12,
            color="black",
            arrowprops=dict(arrowstyle="->", color="black", lw=1.5),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="black", linewidth=1.0),
        )

    ax.set_xlabel("frame latency(ms)")
    ax.set_ylabel("CDF")
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    if xlim is not None and xlim > 0:
        ax.set_xlim(0.0, float(xlim))
    else:
        combined = np.concatenate([race_values, regenhance_values]) if race_values.size or regenhance_values.size else np.asarray([1.0])
        xmax = float(np.percentile(combined, 99.5) * 1.08)
        ax.set_xlim(0.0, max(1.0, xmax))
    ax.tick_params(axis="both", labelsize=14, direction="in")
    ax.grid(True, linestyle="-", linewidth=0.4, alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=14)
    fig.tight_layout(pad=0.35)

    stem = f"{metric}_cdf"
    for ext in ("png", "pdf"):
        out_path = output_dir / f"{stem}.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    summary = {
        "metric": {"name": metric, "label": METRIC_LABELS.get(metric, metric)},
        "tail_frames": int(tail_frames),
        "dynamic_plan": race_summary,
        "static_plan": regenhance_summary,
    }
    summary_path = output_dir / f"{stem}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"dynamic_plan": race_summary, "static_plan": regenhance_summary}


def parse_args() -> argparse.Namespace:
    root = repo_root()
    parser = argparse.ArgumentParser(description="Plot RACE vs RegenHance per-frame latency CDFs.")
    parser.add_argument(
        "--race_csv",
        type=Path,
        default=root / "output_runtime_0614_race_latency" / "frame_latency.csv",
    )
    parser.add_argument(
        "--regenhance_csv",
        type=Path,
        default=root / "output_runtime_0614_regenhance_latency" / "frame_latency.csv",
    )
    parser.add_argument(
        "--metric",
        choices=tuple(METRIC_LABELS),
        default="main_path_latency_ms",
    )
    parser.add_argument(
        "--all_metrics",
        action="store_true",
        help="Generate CDFs for main-path, ready, wall-clock, and logical GOP latency.",
    )
    parser.add_argument("--tail_frames", type=int, default=1500)
    parser.add_argument("--xlim", type=float, default=200.0)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=root / "motivation" / "frame_latency_cdf",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = list(ALL_METRICS) if args.all_metrics else [args.metric]
    all_summary = {}
    for metric in metrics:
        race_values = load_metric_values(args.race_csv, metric, args.tail_frames)
        regenhance_values = load_metric_values(args.regenhance_csv, metric, args.tail_frames)
        summary = plot_latency_cdf(
            race_values=race_values,
            regenhance_values=regenhance_values,
            metric=metric,
            output_dir=args.output_dir,
            tail_frames=args.tail_frames,
            xlim=args.xlim,
        )
        all_summary[metric] = summary
        print(
            f"[{metric}] "
            f"{DYNAMIC_LABEL} p95={summary['dynamic_plan']['p95_ms']:.3f}ms, "
            f"{STATIC_LABEL} p95={summary['static_plan']['p95_ms']:.3f}ms"
        )
    (args.output_dir / "frame_latency_cdf_summary.json").write_text(
        json.dumps(all_summary, indent=2),
        encoding="utf-8",
    )
    print(f"Saved figures to {args.output_dir}")


if __name__ == "__main__":
    main()
