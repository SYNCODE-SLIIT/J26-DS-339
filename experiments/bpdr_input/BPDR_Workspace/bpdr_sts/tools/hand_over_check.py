"""The real component on development recordings: does it repeat the gain of the experiment?  python tools/hand_over_check.py PART OF | all"""
from reader_depth import *
import hand_over as H
D = O / "component"
if __name__ == "__main__":
    if sys.argv[1] != "all":
        for n in ONE[int(sys.argv[1])::int(sys.argv[2])]:
            if (D / f"{n}/component1_report.json").is_file(): continue
            (D / str(n)).mkdir(parents=True, exist_ok=True); x, sr = sf.read(VOC / f"Audio/vocadito_{n}.wav", always_2d=True); p = D / f"{n}/input.wav"; sf.write(p, x[: 20 * sr], sr); t = time.time(); q = H.prepare(p, D / str(n)); print(n, q["handoff_status"], round(time.time() - t), "s", flush=True)
        sys.exit()
    d, st, ch = [], [], []
    for n in ONE:
        q = json.loads((D / f"{n}/component1_report.json").read_text()); c = load(n)[4]; f = lambda a: np.mean([f1(np.array(a).reshape(-1, 3), np.c_[np.array(l)[:, :2], np.round(np.array(l)[:, 2])]) for l in c["labels"]]); st.append(q["handoff_status"])
        if q["accepted_audio"] and "read_before" in q["private"]: d.append([f(q["private"]["read_before"]), f(q["private"]["read_after"])]); ch.append(q["part_changed"])
    d = np.array(d); e = d[:, 1] - d[:, 0]; print({s: st.count(s) for s in set(st)}, "before %.1f after %.1f gain %+.1f" % (*d.mean(0), e.mean()), "up/down", (e > 0).sum(), (e < 0).sum(), "part of the sound changed %.1f%%" % (100 * np.mean(ch)))
