"""Do the shaped files also help or harm readers that were NOT in the loop? (rules in PLAN.md) No new loop.
python tools/reader_transfer.py pyin PART OF | game | all     uses results/reader_loop/chosen.json {"file": "shape" or "depth_12", "b": .., "a": ..}"""
import reader_shape as S; from reader_shape import *
from reader_depth import ONE, load
C = json.loads((O / "chosen.json").read_text()); S.DB_B, S.DB_A = C["b"], C["a"]
def knobs(n): q = json.loads((O / f"{C['file']}_{n}.json").read_text()); return np.array(q["k"]), np.array(q["on"])
def short(x, sr, frame=2048):
    """same code as Vishwa's reader, only with a window half as long"""
    from melody_understanding.audio import prepare_audio
    from melody_understanding.features import extract_features, segment_notes
    with tempfile.TemporaryDirectory() as d: p = Path(d) / "a.wav"; sf.write(p, x, sr, subtype="PCM_16"); a = prepare_audio(p, trim=False)
    return [[q["onset_s"], q["duration_s"], q["pitch_midi"]] for q in segment_notes(extract_features(a, frame_length=frame), a.source_duration_s)]
def game(x, sr):
    import game_notes
    with tempfile.TemporaryDirectory() as d: p = Path(d) / "a.wav"; sf.write(p, x, sr, subtype="PCM_16"); N = game_notes.notes(p, 20.)
    if N is None: sys.exit("GAME: " + game_notes.why)
    return [[a, b - a, float(np.round(m))] for a, b, m in N]
if __name__ == "__main__":
    w = sys.argv[1]
    if w != "all":
        for n in ONE[int(sys.argv[2])::int(sys.argv[3])] if w == "pyin" else ONE:
            p = O / f"other_{w}_{C['file']}_{n}.json"
            if not p.is_file(): x, sr, T, _, _ = load(n); k, on = knobs(n); f = short if w == "pyin" else game; p.write_text(json.dumps([f(x, sr), f(x * gain(k, on, len(x), sr), sr)]))
        sys.exit()
    for w in ("pyin", "game"):
        d = []
        for n in ONE: c = load(n)[4]; f = lambda a: np.mean([f1(np.array(a).reshape(-1, 3), np.c_[np.array(l)[:, :2], np.round(np.array(l)[:, 2])]) for l in c["labels"]]); d.append([f(a) for a in json.loads((O / f"other_{w}_{C['file']}_{n}.json").read_text())])
        d = np.array(d); e = d[:, 1] - d[:, 0]; print({"pyin": "pYIN, window 2048", "game": "GAME (others' work)"}[w], "original %.1f shaped %.1f change %+.1f" % (*d.mean(0), e.mean()), np.percentile(e[np.random.default_rng(0).integers(0, len(e), (4000, len(e)))].mean(1), [2.5, 97.5]).round(1), "singers up/down", (e > 0).sum(), (e < 0).sum())
