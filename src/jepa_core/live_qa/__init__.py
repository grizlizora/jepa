"""Live QA Unix-socket daemon, WorldSession controller, and multi-world reality gate."""

from jepa_core.live_qa.audio_features import (
    AudioSpecEncoder,
    MultimodalJepaFusion,
    TextCommandEncoder,
    frame_aligned_log_mel,
    load_audio_waveform,
)
from jepa_core.live_qa.daemon import LiveQaDaemon, dispatch_command
from jepa_core.live_qa.formal_runner import run_formal_checks
from jepa_core.live_qa.media_analyzer import analyze_media
from jepa_core.live_qa.multi_world_suite import run_multi_world_suite, run_reality_gate
from jepa_core.live_qa.spatial_tracker import (
    SpatialTracker,
    compute_tau_divergence,
    extract_subpixel_roi,
)
from jepa_core.live_qa.stream_engine import LiveStreamEngine
from jepa_core.live_qa.world_session import FAULT_IDS, WORLD_NAMES, WorldSession

__all__ = [
    "FAULT_IDS",
    "WORLD_NAMES",
    "AudioSpecEncoder",
    "LiveQaDaemon",
    "LiveStreamEngine",
    "MultimodalJepaFusion",
    "SpatialTracker",
    "TextCommandEncoder",
    "WorldSession",
    "analyze_media",
    "compute_tau_divergence",
    "dispatch_command",
    "extract_subpixel_roi",
    "frame_aligned_log_mel",
    "load_audio_waveform",
    "run_formal_checks",
    "run_multi_world_suite",
    "run_reality_gate",
]
