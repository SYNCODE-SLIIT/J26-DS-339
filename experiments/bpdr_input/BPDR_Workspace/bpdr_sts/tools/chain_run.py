"""2.6: the whole component before and after the repairs of the chain, on the practice clips of the build singers. From component1_v2: python ../bpdr_sts/tools/chain_run.py PART PARTS OUT"""
# The fourth word was for part D (short bits), which failed its rule and was taken out of the component on 29 December
import sys, glob, json, os, tempfile
sys.path.insert(0, "."); import numpy as np, soundfile as sf, torch; torch.set_num_threads(1)
from component1 import handover as H
i, m, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; os.makedirs(out, exist_ok=True)
for f in sorted(glob.glob("../datasets/tararira_qbh/build/*.wav"))[i::m]:
    g = f"{out}/{os.path.basename(f)[:-4]}.json"
    if os.path.isfile(g): continue
    with tempfile.TemporaryDirectory() as d:
        x = H._to_rate(*H._load(f))[:12 * H.SR]; x = x / max(1e-9, abs(x).max()) * .9; sf.write(d + "/i.wav", x, H.SR); q = {}
        ways = (("before", 0., False), ("after", .3, True)) if len(sys.argv) < 5 else (("after", .3, True),)      # a fourth word: only part D, before = without it
        for n, lead, centre in ways:
            H.LEAD, H.CENTRE = lead, centre; H.BITS = len(ways) == 1; r = H.prepare(d + "/i.wav", d + "/" + n, notes="meant", sure=True); p = r.get("private", {}); q[n] = p.get("read_after") or []; q[n + "_T"] = p.get("inside_notes"); q[n + "_sung"] = p.get("sung_pitch"); q["chart"] = r["chart"]; q["bits"] = r.get("bits_removed"); q["warnings"] = r["warnings"]
        if len(ways) == 1: q["before"], q["before_T"], q["before_sung"] = r.get("read_with_bits") or [], q["after_T"], q["after_sung"]
    json.dump(q, open(g, "w"))
