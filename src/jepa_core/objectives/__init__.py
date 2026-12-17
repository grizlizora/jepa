"""Anti-collapse and flow-matching objectives."""

from jepa_core.objectives.flow_matching import ConditionalFlowField, cfm_loss
from jepa_core.objectives.sadl import SADL, canonical_capacity, excitation_capacity
from jepa_core.objectives.sigreg import SIGReg, kinetic_whitened_sigreg
from jepa_core.objectives.slq_capacity import slq_excitation_capacity

__all__ = [
    "ConditionalFlowField",
    "SADL",
    "SIGReg",
    "canonical_capacity",
    "cfm_loss",
    "excitation_capacity",
    "kinetic_whitened_sigreg",
    "slq_excitation_capacity",
]
