"""Anti-collapse and flow-matching objectives."""

from jepa_core.objectives.flow_matching import ConditionalFlowField, cfm_loss, residual_cfm_loss
from jepa_core.objectives.masked_jepa import (
    MaskedTokenPredictor,
    masked_jepa_loss,
    sample_block_mask,
)
from jepa_core.objectives.sadl import SADL, canonical_capacity, excitation_capacity
from jepa_core.objectives.sigreg import SIGReg, kinetic_whitened_sigreg
from jepa_core.objectives.slq_capacity import slq_excitation_capacity

__all__ = [
    "ConditionalFlowField",
    "MaskedTokenPredictor",
    "SADL",
    "SIGReg",
    "canonical_capacity",
    "cfm_loss",
    "excitation_capacity",
    "kinetic_whitened_sigreg",
    "masked_jepa_loss",
    "residual_cfm_loss",
    "sample_block_mask",
    "slq_excitation_capacity",
]
