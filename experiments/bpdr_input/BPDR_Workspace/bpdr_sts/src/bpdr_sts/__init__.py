"""BPDR-STS: Boundary-Pitch Disentangled Score-Free Speech-to-Singing Musicalization."""

from .contracts import (
    GateDecision,
    MusicalTargetSpan,
    SyllableSpan,
    SynthesisReport,
    VocalMode,
    sha256_file,
    sha256_json,
)
from .decomposition import (
    extract_disentangled_prosody,
    extract_f0_independent,
    plan_heuristic_musical_targets,
)
from .gate import classify_vocal_input, compute_plateau_fraction
from .metrics import evaluate_musicalization
from .vocoder import available_backends, musicalize_waveform

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "VocalMode",
    "GateDecision",
    "SyllableSpan",
    "MusicalTargetSpan",
    "SynthesisReport",
    "sha256_file",
    "sha256_json",
    "compute_plateau_fraction",
    "classify_vocal_input",
    "extract_f0_independent",
    "extract_disentangled_prosody",
    "plan_heuristic_musical_targets",
    "available_backends",
    "musicalize_waveform",
    "evaluate_musicalization",
]
