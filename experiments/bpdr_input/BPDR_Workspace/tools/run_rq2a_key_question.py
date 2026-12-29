"""RQ2a, one run on held-out singers: does one key question, asked only when unsure, give the chord models better input than guessing?

python tools/run_rq2a_key_question.py declare   -> writes the rule and hashes BEFORE any held-out audio is analysed
python tools/run_rq2a_key_question.py run       -> refuses to run without the declaration, if code changed, or if results already exist
"""
import csv, hashlib, json, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
W = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(W / "source"), str(W)]
from tools.fit_key_confidence_dev import M, notes_of, ref_key, vocadito_ref, windows
OUT = W / "results/studio/context"; DEC, RES = OUT / "rq2a_declaration.json", OUT / "rq2a_results.json"
CODE = [W / "source/bpdr_input/studio/musical_context.py", W / "tools/run_rq2a_key_question.py", W / "tools/fit_key_confidence_dev.py", W / "source/bpdr_input/studio/chords.py"]
BPM, P_RIGHT = 100, 0.8
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

def heldout():
    from tools.benchmark_studio_vocadito import load_vocadito_windows
    meta = {r["track_id"]: r["singer_id"] for r in csv.DictReader(open(W / "datasets/vocadito/vocadito_metadata.csv"))}; tr = {w["person"] for w in load_vocadito_windows()}
    rows = []
    for t, s in meta.items():
        if s in tr: continue
        h = vocadito_ref(f"vocadito_{t}"); k, mg = ref_key(h); rows.append((f"vocadito_{t}", s, k, bool(mg >= .05 and M.key_posterior(h, 1.0)["best_class"] == k)))
    return rows

def ref_notes(track, a, b):
    out = []
    for r in csv.reader(open(W / f"datasets/vocadito/Annotations/Notes/{track}_notesA1.csv")):
        on, d = float(r[0]), float(r[2])
        if on < b and on + d > a: s = max(on, a); out.append(dict(onset_s=s - a, duration_s=min(on + d, b) - s, pitch_midi=int(round(69 + 12 * np.log2(float(r[1]) / 440)))))
    return out

def job(row):
    import torch, soundfile as sf; torch.set_num_threads(1)
    from bpdr_input.studio import chords as C, consumer, evidence as E
    track, singer, rk, clear = row; out = []
    def lab(notes, key):
        h = C.harmonize(notes, BPM, key); t = np.arange(0, 32, .3)       # compare on the first pass and its repeats alike
        return [next((c["label"] for c in h["chords"] if c["start_s"] <= x < c["end_s"]), "N") for x in t]
    for i, x in windows(track):
        rn = ref_notes(track, i * 20.0, i * 20.0 + len(x) / E.SR)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "w.wav"; sf.write(p, x, E.SR, subtype="PCM_24"); notes = consumer.shared_extractor_notes(p)
        if len(rn) < 3 or not notes: out.append(dict(track=track, window=i, singer=singer, clear=clear, skipped=True)); continue
        g = M.key_posterior(M.pitch_class_seconds(notes_of(x)["boundary"])); b, s = g["best_class"], g["second_class"]; ref = lab(rn, rk)
        ag = {k: float(np.mean([u == v for u, v in zip(lab(notes, k), ref)])) for k in {0, b, s, rk}}
        def ask(q): return ag[b] if rk not in (b, s) else q * ag[rk] + (1 - q) * ag[s if rk == b else b]     # neither fits: "can't tell", keep the guess
        unsure = g["confidence"] < M.ASK_BELOW
        out.append(dict(track=track, window=i, singer=singer, clear=clear, skipped=False, guess_right=b == rk, in_top2=rk in (b, s), confidence=g["confidence"], asked=unsure, default_C=ag[0], guess=ag[b],
            ask_unsure=ask(P_RIGHT) if unsure else ag[b], ask_unsure_perfect=ask(1.) if unsure else ag[b], ask_unsure_coin_flip=ask(.5) if unsure else ag[b], always_ask=ask(P_RIGHT), always_ask_perfect=ask(1.), key_given=ag[rk]))
    return out

def summary(R):
    S = sorted({r["singer"] for r in R}); by = {k: np.array([np.mean([float(r[k]) for r in R if r["singer"] == s]) for s in S]) for k in R[0] if k not in ("track", "window", "singer", "clear", "skipped")}
    ix = np.random.default_rng(339).integers(0, len(S), (10000, len(S))); ci = lambda v: [round(float(z), 4) for z in (v.mean(), *np.percentile(v[ix].mean(1), [2.5, 97.5]))]
    return dict(windows=len(R), singers=len(S), levels={k: ci(v) for k, v in by.items()}, minus_guess={k: ci(by[k] - by["guess"]) for k in ("default_C", "ask_unsure", "ask_unsure_perfect", "ask_unsure_coin_flip", "always_ask", "always_ask_perfect", "key_given")})

if __name__ == "__main__":
    H = heldout()
    if sys.argv[1] == "declare":
        assert not DEC.exists() and not RES.exists()
        d = dict(schema="rq2a_declaration/0.2", date="2026-12-22", question="Does knowing the key give the chord models better input than guessing it, and how much of that can one question recover?",
            data="Vocadito singers outside the 14 training-role singers, 20 s windows. These singers were used before for note tests, never for key or chords.", tracks=[h[0] for h in H], clear_key_tracks=[h[0] for h in H if h[3]], clear_key_singers=len({h[1] for h in H if h[3]}), all_singers=len({h[1] for h in H}),
            reference="Same chord models given annotator A1's notes and the key found from the whole annotated song (Krumhansl-Kessler). 'Clear key' = a second method agrees and the margin is at least 0.05.",
            fixed=dict(bpm_assumed_in_every_arm=BPM, ask_below=M.ASK_BELOW, evidence_weight=M.KEY_EVIDENCE_WEIGHT, notes="team's current note finder in every arm; key guess uses Component 1 boundary notes", simulated_singer_right=P_RIGHT),
            supersedes="rq2a_declaration_v0.1_superseded.json. No held-out audio had been analysed when it was replaced. Reason: on development singers its main test had a 9% chance of showing a benefit (rq2a_power_dev.json), and its 80%-right singer had no evidence behind it. A crash on the 'no chord' label was also fixed.",
            primary="All tracks, all 15 singers: chord agreement of key_given minus guess, mean over singers, 95% bootstrap over singers (development: +0.079, 99.7% chance of showing it).", supported_if="lower bound above 0", otherwise="not established",
            estimates_only=["ask_unsure (80% right), perfect and coin-flip answers, always asking: gain with interval, no verdict", "break-even: how often the singer must answer correctly for asking to beat guessing", "clear-key tracks"],
            disclosures=["key_given uses the same key as the reference, so it is the best case for capturing the key, not a measured result with singers", "a clear-key track needs the guesser's own scoring method to agree on the full notes, which favours songs that suit the guess", "answers enter as expected values, so the intervals leave out answer randomness", "when neither offered key is right the simulated singer keeps the guess"],
            limits="Simulated answers. Tempo is assumed. Agreement with a reference input, not chord quality.", code_sha256={p.relative_to(W).as_posix(): sha(p) for p in CODE})
        DEC.write_text(json.dumps(d, indent=1), "utf-8"); print({k: d[k] for k in ("clear_key_singers", "all_singers", "clear_key_tracks")})
    else:
        d = json.loads(DEC.read_text("utf-8")); assert not RES.exists(), "already run once"; assert all(sha(W / p) == h for p, h in d["code_sha256"].items()), "code changed after the declaration"
        with ProcessPoolExecutor(4) as ex: R = [r for q in ex.map(job, H) for r in q]
        ok = [r for r in R if not r["skipped"]]; out = dict(schema="rq2a_results/0.2", declaration_sha256=sha(DEC), skipped=len(R) - len(ok), primary_clear_key=summary([r for r in ok if r["clear"]]), all_tracks=summary(ok), rows=R)
        out["clear_key"] = out.pop("primary_clear_key"); m = out["all_tracks"]["minus_guess"]
        out["verdict_key_given_beats_guess"] = "supported" if m["key_given"][1] > 0 else "not established"
        for part in ("all_tracks", "clear_key"):
            for a, b in (("ask_unsure", "ask_unsure_coin_flip"),):
                g = out[part]["minus_guess"]; q, half = g[a][0], g[b][0]; slope = (q - half) / (P_RIGHT - .5); out[part]["break_even_right_answers"] = round(.5 - half / slope, 3) if slope > 0 else None
        RES.write_text(json.dumps(out, indent=1), "utf-8"); print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
