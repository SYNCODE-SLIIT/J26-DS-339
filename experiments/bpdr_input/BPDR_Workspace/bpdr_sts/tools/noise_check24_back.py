"""helper for noise_check24: the same jobs from the end of the list, so that more of them run at once. python tools/noise_check24_back.py PART OF | same"""
import sys, json, hashlib, shutil
import noise_check24 as N
if sys.argv[1] == "same":                                                    # are files made before the page edits the same with today's code?
    for f in sorted(N.OK.glob("*.json"))[:: 4][:4]:
        q = json.loads(f.read_text()); d = N.OK / "files" / f.stem
        for ear, tag in ((False, "old"), (True, "new")): e = N.OK / "same"; e.mkdir(exist_ok=True); N.H.NOISE_EAR = ear; r = N.H.prepare(d / tag / "input.wav", e); a = r["accepted_audio"]; print(f.stem, tag, (hashlib.sha256(open(a, "rb").read()).hexdigest() if a else None) == q[tag + "_hash"], flush=True)
else:
    J = N.jobs(); N.jobs = lambda: J[::-1]; N.run(int(sys.argv[1]), int(sys.argv[2]))
