from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _load_rows(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected runtime_stats JSON list, got {type(data).__name__}")
    return [row for row in data if isinstance(row, dict)]


def _camera_order(cameras: set[str]) -> list[str]:
    return sorted(cameras, key=lambda cam: (len(cam), cam))


def summarize_proposal_flow(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "raw_props": 0.0,
            "candidates": 0.0,
            "placed": 0.0,
            "dropped": 0.0,
        }
    )
    cameras: set[str] = set()
    raw_ids_by_camera: dict[str, set[str]] = defaultdict(set)
    has_raw_counter = False
    has_placement_snapshots = False
    has_deferred_snapshots = False

    for row in rows:
        for camera_id, stats in (row.get("worker_stats_by_camera") or {}).items():
            cameras.add(str(camera_id))
            if "num_proposals" in stats:
                has_raw_counter = True
                summary[str(camera_id)]["raw_props"] += float(stats.get("num_proposals", 0) or 0)

        candidates_by_camera: dict[str, int] = defaultdict(int)
        for candidate in row.get("candidate_snapshots") or []:
            camera_id = str(candidate.get("camera_id", ""))
            if not camera_id:
                continue
            cameras.add(camera_id)
            candidates_by_camera[camera_id] += 1
            summary[camera_id]["candidates"] += 1
            for proposal_id in (candidate.get("metadata") or {}).get("proposal_ids") or []:
                proposal_camera = str(proposal_id).split("_", 1)[0]
                if proposal_camera:
                    cameras.add(proposal_camera)
                    raw_ids_by_camera[proposal_camera].add(str(proposal_id))

        placed_by_camera: dict[str, int] = defaultdict(int)
        placements = row.get("placement_snapshots") or []
        has_placement_snapshots = has_placement_snapshots or bool(placements)
        for placement in placements:
            camera_id = str(placement.get("camera_id", ""))
            if not camera_id:
                continue
            cameras.add(camera_id)
            placed_by_camera[camera_id] += 1
            summary[camera_id]["placed"] += 1

        deferred_snapshots = row.get("deferred_snapshots") or []
        has_deferred_snapshots = has_deferred_snapshots or bool(deferred_snapshots)
        if deferred_snapshots:
            for candidate in deferred_snapshots:
                camera_id = str(candidate.get("camera_id", ""))
                if not camera_id:
                    continue
                cameras.add(camera_id)
                summary[camera_id]["dropped"] += 1
        elif row.get("candidate_snapshots") and row.get("placement_snapshots"):
            for camera_id, candidates in candidates_by_camera.items():
                summary[camera_id]["dropped"] += max(0, candidates - placed_by_camera.get(camera_id, 0))

    if not has_raw_counter:
        for camera_id, proposal_ids in raw_ids_by_camera.items():
            summary[camera_id]["raw_props"] = float(len(proposal_ids))

    if not has_placement_snapshots:
        for camera_id, values in summary.items():
            values["placed"] = values["candidates"]
        if not has_deferred_snapshots:
            for camera_id, values in summary.items():
                values["dropped"] = 0.0

    rows_out: list[dict[str, Any]] = []
    for camera_id in _camera_order(cameras):
        values = summary[camera_id]
        candidates = int(values["candidates"])
        placed = int(values["placed"])
        raw_props = int(values["raw_props"])
        dropped = int(values["dropped"])
        rows_out.append(
            {
                "camera": camera_id,
                "raw_props": raw_props,
                "candidates": candidates,
                "placed": placed,
                "dropped": dropped,
                "candidate_ratio": candidates / raw_props if raw_props > 0 else 0.0,
                "placed_ratio": placed / candidates if candidates > 0 else 0.0,
                "placement_source": "runtime" if has_placement_snapshots else "candidate_fallback",
            }
        )
    return rows_out


def print_markdown(rows: list[dict[str, Any]]) -> None:
    print("| camera | raw_props | candidates | placed | dropped | candidate_ratio | placed_ratio | source |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    for row in rows:
        print(
            "| {camera} | {raw_props} | {candidates} | {placed} | {dropped} | "
            "{candidate_ratio:.2%} | {placed_ratio:.2%} | {placement_source} |".format(**row)
        )
    if any(row.get("placement_source") == "candidate_fallback" for row in rows):
        print(
            "\n[Proposal Flow] placement_snapshots not found; placed/dropped are "
            "approximated from candidate counts. Re-run RACE with the latest "
            "runtime schema for exact per-camera placed/dropped counts."
        )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "camera",
                "raw_props",
                "candidates",
                "placed",
                "dropped",
                "candidate_ratio",
                "placed_ratio",
                "placement_source",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize per-camera RACE proposal flow.")
    parser.add_argument("runtime_stats", type=Path, help="Path to runtime_stats.json.")
    parser.add_argument("--output_csv", type=Path, default=None)
    args = parser.parse_args()

    rows = summarize_proposal_flow(_load_rows(args.runtime_stats))
    print_markdown(rows)
    if args.output_csv is not None:
        write_csv(args.output_csv, rows)
        print(f"[Proposal Flow] CSV saved: {args.output_csv}")


if __name__ == "__main__":
    main()
