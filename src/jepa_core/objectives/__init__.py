"""Anti-collapse and flow-matching objectives."""

from jepa_core.objectives.flow_matching import ConditionalFlowField, cfm_loss
from jepa_core.objectives.sadl import SADL, canonical_capacity, excitation_capacity
from jepa_core.objectives.sigreg import SIGReg

__all__ = [
    "ConditionalFlowField",
    "SADL",
    "SIGReg",
    "canonical_capacity",
    "cfm_loss",
    "excitation_capacity",
]
