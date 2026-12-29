"""Genre-aware vocal expression profiles for BPDR-STS Mode 3 musicalization."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class GenreProfile:
    """Audio-level and target-planning vocal expression parameters for a musical genre."""

    name: str
    register_lift_st: float
    scale: str
    bpm: float
    max_dur_scale: float
    vibrato_cents: float
    vibrato_hz: float
    scoop_cents: float
    presence_db: float
    lowpass_hz: Optional[float]
    reverb_wet: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


GENRE_PROFILES: Dict[str, GenreProfile] = {
    "pop": GenreProfile(
        name="pop",
        register_lift_st=3.0,
        scale="major",
        bpm=104.0,
        max_dur_scale=1.75,
        vibrato_cents=15.0,
        vibrato_hz=5.3,
        scoop_cents=-28.0,
        presence_db=2.0,
        lowpass_hz=None,
        reverb_wet=0.08,
    ),
    "jazz": GenreProfile(
        name="jazz",
        register_lift_st=2.5,
        scale="major",
        bpm=92.0,
        max_dur_scale=1.80,
        vibrato_cents=13.0,
        vibrato_hz=5.0,
        scoop_cents=-32.0,
        presence_db=1.0,
        lowpass_hz=7800.0,
        reverb_wet=0.10,
    ),
    "lofi": GenreProfile(
        name="lofi",
        register_lift_st=1.8,
        scale="pentatonic",
        bpm=82.0,
        max_dur_scale=1.85,
        vibrato_cents=10.0,
        vibrato_hz=4.8,
        scoop_cents=-22.0,
        presence_db=0.0,
        lowpass_hz=6000.0,
        reverb_wet=0.11,
    ),
    "gospel": GenreProfile(
        name="gospel",
        register_lift_st=3.5,
        scale="major",
        bpm=96.0,
        max_dur_scale=2.00,
        vibrato_cents=20.0,
        vibrato_hz=5.5,
        scoop_cents=-38.0,
        presence_db=2.5,
        lowpass_hz=None,
        reverb_wet=0.12,
    ),
}


def get_genre_profile(genre: str = "pop") -> GenreProfile:
    """Resolve a genre name (case/hyphen-insensitive) to its frozen GenreProfile."""
    key = (genre or "pop").strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    if key not in GENRE_PROFILES:
        valid = ", ".join(sorted(GENRE_PROFILES.keys()))
        raise ValueError(f"Unknown genre '{genre}'. Valid genres: {valid}")
    return GENRE_PROFILES[key]


__all__ = ["GenreProfile", "GENRE_PROFILES", "get_genre_profile"]
