"""Vishwa's own code with a window half as long (2048), only for comparison."""
import tempfile
from pathlib import Path
import soundfile as sf
def half_window(x, sr):
    from melody_understanding.audio import prepare_audio
    from melody_understanding.features import extract_features, segment_notes
    with tempfile.TemporaryDirectory() as d: p = Path(d) / "a.wav"; sf.write(p, x, sr, subtype="PCM_16"); a = prepare_audio(p, trim=False)
    return [[q["onset_s"], q["duration_s"], q["pitch_midi"]] for q in segment_notes(extract_features(a, frame_length=2048), a.source_duration_s)]
