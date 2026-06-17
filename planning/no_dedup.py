from __future__ import annotations

from typing import TYPE_CHECKING

from RACE.artifacts import Proposal

if TYPE_CHECKING:
    from RACE.runtime.schemas import Cluster


def build_no_dedup_clusters(
    frame_id: int,
    frame_props: dict[str, list[Proposal]],
    cluster_cls: type[Cluster],
) -> list[Cluster]:
    """Build independent proposal clusters for the no-dedup baseline."""

    clusters: list[Cluster] = []
    cluster_idx = 0
    for cam_id in sorted(frame_props):
        for proposal in frame_props.get(cam_id, []):
            clusters.append(
                cluster_cls(
                    cluster_id=f"f{frame_id:06d}_{cam_id}_p{cluster_idx:04d}",
                    frame_id=frame_id,
                    proposals=[proposal],
                    metadata={"baseline": "object_no_cross_camera_dedup"},
                )
            )
            cluster_idx += 1
    return clusters


build_single_view_clusters = build_no_dedup_clusters
