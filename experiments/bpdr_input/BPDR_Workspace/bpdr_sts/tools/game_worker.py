"""Helper that keeps GAME loaded and answers one recording at a time. Started by game_notes.py inside GAME's own environment.
GAME (Generative Adaptive MIDI Extractor) is made by Team OpenVPI, MIT licence: https://github.com/openvpi/GAME . Not our work.
Same settings as GAME's own command line (thresholds .2, radius .02 s, 8 steps); the random seed is fixed so that a recording always gives the same notes."""
import json, sys
from pathlib import Path
say = sys.stdout; sys.stdout = sys.stderr       # GAME's own messages must not mix with the answers
G, MODEL = Path(sys.argv[1]), Path(sys.argv[2]); sys.path.insert(0, str(G))
import librosa, torch
from inference.api import load_inference_model
from inference.slicer2 import Slicer
from lib.config.schema import ValidationConfig
torch.set_num_threads(4); M, _ = load_inference_model(MODEL); sr = M.inference_config.features.audio_sample_rate; C = ValidationConfig(d3pm_sample_t0=0., d3pm_sample_steps=8, d3pm_sample_ts=None, boundary_decoding_threshold=.2, boundary_decoding_radius=round(.02 / M.timestep), note_presence_threshold=.2); ts = torch.tensor(C.d3pm_sample_ts_resolved)
@torch.inference_mode()
def notes(path, seconds):
    torch.manual_seed(339); x, _ = librosa.load(path, sr=sr, mono=True, duration=seconds); out = []
    for c in Slicer(sr=sr, threshold=-40., min_length=1000, min_interval=200, max_sil_kept=100).slice(x):
        w = torch.from_numpy(c["waveform"]).float()[None]; end = w.shape[1] / sr; d, there, s = M(waveform=w, known_durations=torch.tensor([[end]]), language=torch.tensor([0]), t=ts.to(w), boundary_threshold=torch.tensor(.2), boundary_radius=torch.tensor(C.boundary_decoding_radius), score_threshold=torch.tensor(.2)); b = d[0].cumsum(0); a = b - d[0]
        out += [[p + c["offset"], q + c["offset"], m] for p, q, m, ok in zip(a.clamp(max=end).tolist(), b.clamp(max=end).tolist(), s[0].tolist(), there[0].tolist()) if ok and q > p]
    out.sort(); last = 0.; keep = []
    for a, b, m in out:
        a = max(a, last)
        if b > a: keep.append([round(a, 4), round(b, 4), round(m, 4)]); last = b
    return keep
say.write('{"ready": true}\n'); say.flush()
for line in sys.stdin:
    try: q = json.loads(line); r = dict(notes=notes(q["path"], q.get("seconds", 20)))
    except Exception as e: r = dict(error=f"{type(e).__name__}: {e}")
    say.write(json.dumps(r) + "\n"); say.flush()
