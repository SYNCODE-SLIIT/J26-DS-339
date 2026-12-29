"""How many notes does the next part hear where nobody sings? Practice recordings already on disk (untouched, and after 2.3)."""
import sys, json; from pathlib import Path; import numpy as np
R = Path(__file__).resolve().parents[1]
for kind in ("hum", "sung"):
    for tag in ("raw", "old"):
        n = g = c = k = 0
        for p in (R / "results/noise_check24").glob(f"{kind}_*_clean.json"):
            q = json.loads(p.read_text()); T = q.get(tag)
            if not T: continue
            m = np.array(T)[:, 2]; n += len(m); g += int((m < 36).sum()); c += int((m < 36).any()); k += 1
        print(kind, tag, "recordings", k, "notes", n, "below 65 Hz", g, "recordings with one", c)
