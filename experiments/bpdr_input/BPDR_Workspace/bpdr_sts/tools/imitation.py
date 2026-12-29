"""The sung imitation set (Zenodo 5001716, CC0): 34 people sing back 45 five-note tunes. The four parts of the archive are read as one file.
Only the people and tunes of one side are ever unpacked by name. python tools/imitation.py split | unpack dev"""
import io, json, re, sys, zipfile, collections
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; D = R.parent / "datasets/sung_imitation"; OUT = R / "results/imitation"; OUT.mkdir(parents=True, exist_ok=True); STEP = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
num = lambda s: 12 * (int(re.search(r"\d", s)[0]) + 1) + STEP[s[0]] + ("sharp" in s)
class Joined(io.RawIOBase):
    def __init__(s, P): s.F = [open(p, "rb") for p in P]; s.n = [Path(p).stat().st_size for p in P]; s.t = sum(s.n); s.p = 0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = o if w == 0 else s.p + o if w == 1 else s.t + o; return s.p
    def readinto(s, b):
        q = s.p
        for f, n in zip(s.F, s.n):
            if q < n: f.seek(q); d = f.read(min(len(b), n - q)); b[: len(d)] = d; s.p += len(d); return len(d)
            q -= n
        return 0
def archive(): return zipfile.ZipFile(io.BufferedReader(Joined([D / f"xa{c}" for c in "abcd"]), 1 << 20))
def clips(z):
    """from file names only: person, tune (steps between notes), the five notes, place in the archive"""
    out = []
    for i in z.infolist():
        m = re.fullmatch(r"data/subject_(s\d+)/sing_recordings/s\d+_trial(\d+)_(.*)\.wav", i.filename)
        if m: n = [num(q) for q in m[3].split("_")]; out.append(dict(who=m[1], trial=int(m[2]), notes=n, tune=",".join(str(b - a) for a, b in zip(n, n[1:])), file=i.filename))
    return out
def split():
    f = OUT / "split.json"
    if f.is_file(): return json.loads(f.read_text())
    C = clips(archive()); rng = np.random.default_rng(20261228); W = sorted({c["who"] for c in C}); low = {c["who"] for c in C if min(c["notes"]) < 57}; T = sorted({c["tune"] for c in C}); dev = sorted(rng.permutation(sorted(low))[:3].tolist() + rng.permutation(sorted(set(W) - low))[:11].tolist()); tunes = sorted(rng.permutation(T)[:30].tolist())
    s = dict(dev_people=dev, final_people=[w for w in W if w not in dev], dev_tunes=tunes, final_tunes=[t for t in T if t not in tunes], low=sorted(low)); f.write_text(json.dumps(s, indent=1)); return s
def unpack(side):
    s = split(); z = archive(); n = 0
    for c in clips(z):
        if c["who"] in s[side + "_people"] and c["tune"] in s[side + "_tunes"]:
            f = OUT / side / f"{c['who']}_{c['trial']}.wav"; f.parent.mkdir(exist_ok=True)
            if not f.is_file(): f.write_bytes(z.read(c["file"])); f.with_suffix(".json").write_text(json.dumps(c))
            n += 1
    print(side, n)
if __name__ == "__main__":
    if sys.argv[1] == "split": s = split(); print({k: len(v) for k, v in s.items()}, "low in dev", len(set(s["low"]) & set(s["dev_people"])))
    elif sys.argv[2] == "dev" or (R.parent / "PLAN.md").read_text(encoding="utf8").count("IMITATION FINAL: LOCKED"): unpack(sys.argv[2])
    else: print("the final side stays closed until the rule is locked in PLAN.md")
