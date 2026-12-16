"""Simplified Mixture-of-Experts Link Predictor (FuseLinker-MoE)."""

from fuselinker_moe.model import FuseLinkerMoE
from fuselinker_moe.path_expert import CompactPathEngine, PathExpertScorer

__all__ = ["FuseLinkerMoE", "CompactPathEngine", "PathExpertScorer"]
