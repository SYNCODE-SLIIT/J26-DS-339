"""Voice and band apart, on the graphics chip. Run with checkpoints/melody-extraction/.venv-xpu.  time | run FILE_LIST OUT_DIR"""
import gc, json, sys, time
from pathlib import Path
import numpy as np, torch, yaml
M = Path(__file__).resolve().parents[3] / "checkpoints/melody-extraction/models/mlx-audio-separator"; N = 176400
def free_gb():
    import ctypes
    class S(ctypes.Structure): _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("total", "free", "a", "b", "c", "d", "e")]
    q = S(); q.n = ctypes.sizeof(S); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(q)); return q.free / 2 ** 30
def load(dtype):
    from audio_separator.separator.uvr_lib_v5.roformer.bs_roformer import BSRoformer
    import inspect
    c = yaml.load(open(next(M.glob("*.yaml"))), Loader=yaml.FullLoader)["model"]; ok = inspect.signature(BSRoformer.__init__).parameters; m = BSRoformer(**{k: v for k, v in c.items() if k in ok}); s = torch.load(next(M.glob("*.ckpt")), map_location="cpu", weights_only=True); m.load_state_dict(s.get("state_dict", s)); del s; m.eval()
    if dtype is not None: m.layers.to(dtype)          # the big layers only; the sound itself stays exact
    for *_, a, b in m.layers: _groups(a, 16); _groups(b, 64)
    gc.collect(); return m.to("xpu")
def _groups(tr, n):
    """these layers treat many rows independently, so doing them in small groups gives the same answer with less memory"""
    f = tr.forward; tr.forward = lambda z, *a, **k: torch.cat([f(q, *a, **k) for q in z.split(n)])
@torch.inference_mode()
def voice(m, x, dtype=torch.float16):
    """x: 2 x samples at 44100. Halves of neighbouring pieces overlap by half a second and are faded into each other."""
    n = x.shape[1]; F = 22050; step = N - F; out = np.zeros_like(x); w = np.zeros(n, np.float32); f = np.ones(N, np.float32); r = np.linspace(0, 1, F, dtype=np.float32); f[:F] = r + 1e-3; f[-F:] = r[::-1] + 1e-3
    for a in range(0, max(1, n - F), step):
        q = np.zeros((2, N), np.float32); z = x[:, a:a + N]; q[:, :z.shape[1]] = z
        with torch.autocast("xpu", dtype=dtype, enabled=dtype is not None): y = m(torch.from_numpy(q)[None].to("xpu"))
        y = y.float().cpu().numpy().reshape(2, -1)[:, :z.shape[1]]; k = y.shape[1]; out[:, a:a + k] += y * f[:k]; w[a:a + k] += f[:k]
    return out / np.maximum(w, 1e-6)
if __name__ == "__main__":
    import soundfile as sf
    if sys.argv[1] == "time":
        p = sys.argv[2]; import librosa; x, _ = librosa.load(p, sr=44100, mono=True, offset=40, duration=22); x = np.stack([x, x]); m = load(None); ref = None
        for d in (None, torch.bfloat16, torch.float16):
            t = time.time(); v = voice(m, x, d); torch.xpu.synchronize(); t1 = time.time() - t; t = time.time(); v = voice(m, x, d); ref = v if ref is None else ref; print(d, "first", round(t1, 1), "s, then", round(time.time() - t, 1), "s for 22 s of sound; difference from exact", round(float(np.sqrt(np.mean((v - ref) ** 2)) / np.sqrt(np.mean(ref ** 2))), 4), "voice share of level", round(float(np.std(v) / np.std(x)), 2), flush=True)
    if sys.argv[1] == "run":
        # one 22 s piece per song: 22 s voice (22050 Hz, one channel) and 22 s band. Artists are kept in the list so that they can be held apart.
        import csv, librosa
        K = Path(__file__).resolve().parents[1] / "results/race/song_key"; J = Path(__file__).resolve().parents[2] / "datasets/mtg-jamendo"; OUT = J.parent / "jamendo_voice"; OUT.mkdir(exist_ok=True); (OUT / ".gitignore").write_text("*\n"); T = [r for r in csv.DictReader(open(J / "melody-extraction-pipeline/manifest.csv", encoding="utf8")) if float(r["duration_annotation_sec"]) >= 90]; rng = np.random.default_rng(339); rng.shuffle(T); seen, L = {}, []
        for r in T:       # at most two songs of one artist
            if seen.get(r["artist_id"], 0) < 2: seen[r["artist_id"]] = seen.get(r["artist_id"], 0) + 1; L.append(r)
        want = int(sys.argv[2]); m = load(torch.float16); done = len(list(OUT.glob("*.json"))); print("songs", len(T), "after the artist limit", len(L), "done before", done, flush=True); t0 = time.time(); new = 0
        for r in L:
            if done + new >= want: break
            q = OUT / f"{r['track_id']}.json"
            if q.is_file(): continue
            LB = {z["id"]: z for u in K.glob("labels_?.json") for z in json.loads(u.read_text())}
            if any(z in r["tags"] for z in ("---rap", "---hiphop")) or r["track_id"] in LB and LB[r["track_id"]]["agree"] < 3: continue
            if free_gb() < 2: print("memory is short, closed", flush=True); sys.exit(75)
            p = J / "vocal-tagged-audio" / r["source_mp3"].split("vocal-tagged-audio/")[1]
            try: a = .4 * float(r["duration_annotation_sec"]); x, _ = librosa.load(p, sr=44100, mono=True, offset=a, duration=22)
            except Exception as e: print("cannot read", r["track_id"], type(e).__name__, flush=True); continue
            if len(x) < 21 * 44100: continue
            v = voice(m, np.stack([x, x]), torch.float16).mean(0); torch.xpu.empty_cache(); e = np.sqrt(np.mean(v[:len(v) // 4410 * 4410].reshape(-1, 4410) ** 2, 1)); share = float(np.mean(e > .02 * np.abs(x).max())); b = x - v; f = lambda z: librosa.resample(z, orig_sr=44100, target_sr=22050)
            sf.write(OUT / f"{r['track_id']}_voice.flac", f(v), 22050); sf.write(OUT / f"{r['track_id']}_band.flac", np.clip(f(b), -1, 1), 22050); q.write_text(json.dumps(dict(id=r["track_id"], artist=r["artist_id"], start=a, song=str(p.name), sung=share, voice=float(np.std(v)), band=float(np.std(b)), tags=r["tags"]))); new += 1
            if new % 10 == 0: print(done + new, f"{(time.time() - t0) / new:.0f} s a song", flush=True)
        print("songs ready", done + new, flush=True)
