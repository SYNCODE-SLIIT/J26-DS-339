"""GAME's pitch for note edges found by our own finder. Run with .venv-game.  python tools/game_pitch.py EDGES.json OUT.json MODEL.pt
EDGES: {wav path: [[on, off], ...]}. OUT: {wav path: [[on, off, semitone or null], ...]} - null when GAME hears no note there."""
import json, sys, time
from pathlib import Path
G = Path(__file__).resolve().parents[3] / "checkpoints/melody-extraction/tools/GAME"; sys.path.insert(0, str(G))
import librosa, torch
from inference.api import load_inference_model
E = json.loads(Path(sys.argv[1]).read_text()); out = {}; t0 = time.time(); torch.set_num_threads(4); m, _ = load_inference_model(Path(sys.argv[3])); sr = m.inference_config.features.audio_sample_rate; st = m.timestep
with torch.inference_mode():
    for p, N in E.items():
        x, _ = librosa.load(p, sr=sr, mono=True); out[p] = []
        a = 0
        while a < len(N):       # windows of at most 30 s, cut between notes
            b = a + 1
            while b < len(N) and N[b][1] - N[a][0] < 30: b += 1
            o = max(0., N[a][0] - .5); w = torch.from_numpy(x[int(o * sr):int((N[b - 1][1] + .5) * sr)])[None]; _, est, mask = m.forward_encoder(w, torch.tensor([w.shape[1] / sr])); T = est.shape[1]; reg = torch.ones(1, T, dtype=torch.long); k = 1; idx = []
            for on, off in N[a:b]:
                i, j = round((on - o) / st), round((off - o) / st); i = min(max(i, 0), T - 1); j = min(max(j, i + 1), T); k += 1; reg[0, i:] = k; idx.append(k - 1); k += 1; reg[0, j:] = k
            here, s = m.forward_estimator(est, reg * mask, mask, k, torch.tensor(.2)); out[p] += [[on, off, float(s[0, q]) if bool(here[0, q]) else None] for (on, off), q in zip(N[a:b], idx)]; a = b
Path(sys.argv[2]).write_text(json.dumps(out)); z = [q[2] is None for v in out.values() for q in v]; print(len(out), "recordings", len(z), "notes, no pitch for", sum(z), f"{time.time() - t0:.0f} s")
