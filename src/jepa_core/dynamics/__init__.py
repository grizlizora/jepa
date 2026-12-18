"""Symplectic dynamics, viability SDF, and CoW fast weights."""

from jepa_core.dynamics.belief_filter import BeliefState, LatentBeliefFilter
from jepa_core.dynamics.cow_fast_weights import CoWFastLinear
from jepa_core.dynamics.generic_entropy import GenericEntropyStep
from jepa_core.dynamics.semantic_channel import (
    SemanticTransitionNet,
    metric_midpoint_dissipate,
)
from jepa_core.dynamics.slot_symplectic import SlotSymplecticPredictor
from jepa_core.dynamics.spatial_particle_filter import Spatial3DParticleFilter, focal_norm
from jepa_core.dynamics.symplectic import PotentialNet, SymplecticPredictor
from jepa_core.dynamics.tao_symplectic import FullSPDMetricNet, GaugeConnectionNet, tao_step_4d
from jepa_core.dynamics.viability_sdf import (
    ViabilitySDF,
    calibrate_conformal_tau,
    directional_eikonal_loss,
    eikonal_loss,
    hj_viability_loss,
    reversibility_margin,
    self_supervised_sdf_loss,
    update_conformal_tau,
)

__all__ = [
    "BeliefState",
    "CoWFastLinear",
    "FullSPDMetricNet",
    "GaugeConnectionNet",
    "GenericEntropyStep",
    "LatentBeliefFilter",
    "PotentialNet",
    "SemanticTransitionNet",
    "SlotSymplecticPredictor",
    "Spatial3DParticleFilter",
    "SymplecticPredictor",
    "ViabilitySDF",
    "calibrate_conformal_tau",
    "directional_eikonal_loss",
    "eikonal_loss",
    "focal_norm",
    "hj_viability_loss",
    "metric_midpoint_dissipate",
    "reversibility_margin",
    "self_supervised_sdf_loss",
    "tao_step_4d",
    "update_conformal_tau",
]
