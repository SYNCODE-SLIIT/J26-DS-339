"""Copies the few research modules and the three kept note finders into the clean component folder. python tools/build_component1_engine.py"""
import hashlib, json
from pathlib import Path
import numpy as np, torch
R = Path(__file__).resolve().parents[1]; E = R.parent / "component1/component1/engine"; src = R / "src/bpdr_sts"; out = {}
def put(name, text, frm): (E / name).write_text(text, encoding="utf-8", newline="\n"); out[name] = dict(copied_from=frm.relative_to(R.parent).as_posix(), source_sha256=hashlib.sha256(frm.read_bytes()).hexdigest())
for n in ("contracts", "decomposition", "gate", "preprocess", "note_repair", "voice_kind", "hum_reader"):
    s = (src / f"{n}.py").read_text(encoding="utf-8")
    if n == "hum_reader": assert "from .hum_tune import _octave" in s; s = s.replace("from .hum_tune import _octave", "from . import octave as _octave")
    put(f"{n}.py", s, src / f"{n}.py")
put("voice_kind.json", (src / "voice_kind.json").read_text(encoding="utf-8"), src / "voice_kind.json"); o = R.parent / "source/bpdr_input/studio/octave.py"; put("octave.py", o.read_text(encoding="utf-8"), o)
(E / "__init__.py").write_text('"""Copied research modules (see origin.json). Change them in bpdr_sts and run tools/build_component1_engine.py."""\n', encoding="utf-8"); A = {}
for i in (1, 2, 3):
    p = R / f"results/race/finder_{i}.pt"; d = torch.load(p, map_location="cpu", weights_only=True); A[f"{i}/cut"] = np.float64(d["cut"]); A.update({f"{i}/{k}": v.numpy() for k, v in d["state"].items()}); out[f"finder {i} in note_finders.npz"] = dict(copied_from=p.relative_to(R.parent).as_posix(), source_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
np.savez_compressed(E / "note_finders.npz", **A); (E / "origin.json").write_text(json.dumps(out, indent=1)); print(sorted(p.name for p in E.iterdir()), round(sum(p.stat().st_size for p in E.iterdir()) / 1e6, 1), "MB")
