"""Data contracts and SHA-256 provenance helpers for BPDR-STS."""

from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class VocalMode(str, Enum):
    """Routing decision for an incoming vocal recording."""

    REJECT = "REJECT"
    CLEAN_SINGING = "CLEAN_SINGING"
    AMATEUR_DRIFTING_SINGING = "AMATEUR_DRIFTING_SINGING"
    SPEECH_OR_SPEAK_SINGING = "SPEECH_OR_SPEAK_SINGING"


@dataclass(frozen=True)
class GateDecision:
    """Quality and musicality gate output."""

    mode: VocalMode
    reason: str
    plateau_fraction: float
    voiced_ratio: float
    clipped_fraction: float
    rms_db: float
    duration_s: float
    harmonizability_score: float = 0.0
    global_drift_cents: float = 0.0
    polyphony_bleed_risk: float = 0.0
    polyphony_warning: bool = False
    advisories: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["mode"] = self.mode.value
        d["advisories"] = list(self.advisories)
        return d


@dataclass(frozen=True)
class SyllableSpan:
    """Disentangled boundary and prosodic pitch summary for one syllable/vocal event."""

    span_id: int
    onset_s: float
    peak_s: float
    offset_s: float
    duration_s: float
    vowel_core_start_s: float
    vowel_core_end_s: float
    median_f0_hz: float
    rel_semitones: float
    f0_slope_semi_per_s: float
    mean_energy_db: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MusicalTargetSpan:
    """Target singing boundary/duration and pitch plateau for one syllable span."""

    span_id: int
    onset_s: float
    offset_s: float
    vowel_core_start_s: float
    vowel_core_end_s: float
    source_f0_hz: float
    target_f0_hz: float
    target_midi: int
    target_duration_s: float
    duration_scale: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SynthesisReport:
    """Provenance and execution summary for waveform musicalization."""

    backend: str
    sample_rate: int
    input_duration_s: float
    output_duration_s: float
    spans_applied: int
    peak_amplitude: float
    warnings: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    """Compute deterministic SHA-256 hex digest of a JSON-serialisable object."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
