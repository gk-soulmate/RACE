"""Runtime package public API.

This package-level re-export keeps existing imports such as
``from RACE.runtime import GOPOrchestrator`` working while runtime internals
are split into smaller modules.
"""

from RACE.runtime.gpu_pipeline import DetectionRunner
from RACE.runtime.orchestrator import GOPOrchestrator, ProposalMatcher, homography_loader_cameras
from RACE.runtime.schemas import Cluster, PreparedGOP, RawGOPInput, WorkerGOPJob
from RACE.runtime.workers import OnlineProposalGenerator, ProposalWorkerPool

__all__ = [
    "Cluster",
    "DetectionRunner",
    "GOPOrchestrator",
    "OnlineProposalGenerator",
    "PreparedGOP",
    "ProposalMatcher",
    "ProposalWorkerPool",
    "RawGOPInput",
    "WorkerGOPJob",
    "homography_loader_cameras",
]
