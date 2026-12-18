"""Minimal Hybrid Quantum-Biological JEPA Core."""

from jepa_core.contracts import (
    PhaseSpaceLayout,
    StateBundle,
    ToyConfig,
    assert_btd,
    assert_btnd,
    check_finite,
    fp32_context,
    get_device,
    seed_everything,
)
from jepa_core.dynamics import (
    BeliefState,
    CoWFastLinear,
    GenericEntropyStep,
    LatentBeliefFilter,
    SlotSymplecticPredictor,
    Spatial3DParticleFilter,
    SymplecticPredictor,
    ViabilitySDF,
)
from jepa_core.eval import orthogonal_procrustes_align
from jepa_core.models import (
    AudioSpecEncoder,
    CrossModalJEPA,
    MultimodalJepaFusion,
    SlotVisualEncoder,
    TextCommandEncoder,
    VisualConvEncoder,
)
from jepa_core.objectives import (
    SADL,
    ConditionalFlowField,
    MaskedTokenPredictor,
    SIGReg,
    cfm_loss,
    masked_jepa_loss,
    residual_cfm_loss,
)
from jepa_core.planners import (
    ExAbsHierarchicalPlanner,
    IntentActionActor,
    ShieldedPlanner,
)
from jepa_core.registry import ENCODERS, OBJECTIVES, PLANNERS, PREDICTORS, Registry

__version__ = "1.0.0"

__all__ = [
    "AudioSpecEncoder",
    "BeliefState",
    "ConditionalFlowField",
    "CoWFastLinear",
    "CrossModalJEPA",
    "ENCODERS",
    "ExAbsHierarchicalPlanner",
    "GenericEntropyStep",
    "IntentActionActor",
    "LatentBeliefFilter",
    "MaskedTokenPredictor",
    "MultimodalJepaFusion",
    "OBJECTIVES",
    "PLANNERS",
    "PREDICTORS",
    "PhaseSpaceLayout",
    "Registry",
    "SADL",
    "SIGReg",
    "ShieldedPlanner",
    "SlotSymplecticPredictor",
    "SlotVisualEncoder",
    "Spatial3DParticleFilter",
    "StateBundle",
    "SymplecticPredictor",
    "TextCommandEncoder",
    "ToyConfig",
    "ViabilitySDF",
    "VisualConvEncoder",
    "assert_btd",
    "assert_btnd",
    "cfm_loss",
    "check_finite",
    "fp32_context",
    "get_device",
    "masked_jepa_loss",
    "orthogonal_procrustes_align",
    "residual_cfm_loss",
    "seed_everything",
]
