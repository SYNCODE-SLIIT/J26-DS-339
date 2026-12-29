import json, random, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tools")]
import numpy as np, soundfile as sf
from starlette.applications import Starlette
from starlette.testclient import TestClient
import pair_test as P
N = [1, 2, 11, 12, 27, 37]
class PairTest(unittest.TestCase):
    def test_order(self):
        for s in range(200):
            T = P.order(N, random.Random(s)); self.assertEqual(len(T), 28); self.assertTrue(all(a["singer"] != b["singer"] for a, b in zip(T, T[1:]))); F = [t for t in T if not t["repeat"]]; self.assertEqual(len({(t["singer"], t["kind"]) for t in F}), 24)
            for k, (x, _) in P.KINDS.items(): self.assertEqual(sum(t["a"] == x for t in F if t["kind"] == k), 3)
            for i, t in enumerate(T):
                if t["repeat"]: j = next(j for j, u in enumerate(T) if u["singer"] == t["singer"] and u["kind"] == t["kind"]); self.assertGreaterEqual(i - j, 6); self.assertFalse(T[j]["repeat"]); self.assertEqual((T[j]["a"], T[j]["b"]), (t["b"], t["a"])); self.assertIn(t["kind"], P.CLEAR)
    def run_all(self, pick):
        d = Path(tempfile.mkdtemp()); (d / "c").mkdir(); (d / "c/clips.json").write_text(json.dumps({str(n): {} for n in N})); [(d / "c" / f"{n}_{w}.wav").write_bytes(f"{n}_{w}".encode()) for n in N for w in ("right", "half", "far", "near", "whole")]
        with mock.patch.object(P, "CLIPS", d / "c"), mock.patch.object(P, "ANSWERS", d / "a"), mock.patch.object(P, "LEAST", 0.):
            w = TestClient(Starlette(routes=P.routes)); self.assertEqual(w.post("/pair/start", json={}).status_code, 400); s = w.post("/pair/start", json=dict(lessons="none")).json(); self.assertEqual(set(s), {"id", "total"}); u = f"/pair/{s['id']}"; f = d / "a" / f"{s['id']}.json"; T = json.loads(f.read_text())["trials"]
            self.assertEqual(w.post(u + "/choose", json=dict(i=2, choice="a")).status_code, 400); self.assertEqual(w.post(u + "/choose", json=dict(i=0, choice="c")).status_code, 400); self.assertEqual(w.get(u + "/0c.wav").status_code, 404)
            for i, t in enumerate(T):
                for side in "ab": g = w.get(f"{u}/{i}{side}.wav"); self.assertEqual(g.content.decode(), f"{t['singer']}_{t[side]}"); self.assertIn("clip.wav", g.headers["content-disposition"])
                self.assertEqual(w.get(u + "/state").json(), dict(next=i, total=28)); j = w.post(u + "/choose", json=dict(i=i, choice=pick(t), plays=[1, 1], seconds=20)).json(); self.assertEqual(j, dict(next=i + 1, done=i == 27))
            return json.loads(f.read_text())["result"]
    def test_too_fast_is_refused(self):
        d = Path(tempfile.mkdtemp()); (d / "c").mkdir(); (d / "c/clips.json").write_text(json.dumps({str(n): {} for n in N}))
        with mock.patch.object(P, "CLIPS", d / "c"), mock.patch.object(P, "ANSWERS", d / "a"):
            w = TestClient(Starlette(routes=P.routes)); u = f"/pair/{w.post('/pair/start', json=dict(lessons='none')).json()['id']}"; go = lambda i: w.post(u + "/choose", json=dict(i=i, choice="a", seconds=12.5)).status_code; t = P.time.time()
            self.assertEqual(go(0), 429); self.assertEqual(w.post(u + "/choose", content=b"{i:0}").status_code, 400)
            with mock.patch.object(P.time, "time", lambda: t + 12): self.assertEqual(go(0), 200); self.assertEqual(go(1), 429)
            self.assertEqual(w.get(u + "/state").json()["next"], 1)
    def test_requires_combined_full_clip_duration(self):
        d = Path(tempfile.mkdtemp()); (d / "c").mkdir(); (d / "c/clips.json").write_text(json.dumps({str(n): {} for n in N}))
        for n in N:
            for w_name in ("right", "half", "far", "near", "whole"):
                sf.write(d / "c" / f"{n}_{w_name}.wav", np.zeros(16000 * 6, dtype=np.float32), 16000, subtype="PCM_16")
        with mock.patch.object(P, "CLIPS", d / "c"), mock.patch.object(P, "ANSWERS", d / "a"):
            w = TestClient(Starlette(routes=P.routes)); u = f"/pair/{w.post('/pair/start', json=dict(lessons='none')).json()['id']}"; go = lambda i: w.post(u + "/choose", json=dict(i=i, choice="a", seconds=12.5)).status_code; t = P.time.time()
            with mock.patch.object(P.time, "time", lambda: t + 11.5): self.assertEqual(go(0), 429)
            with mock.patch.object(P.time, "time", lambda: t + 12.1): self.assertEqual(go(0), 200); self.assertEqual(go(1), 429)
            with mock.patch.object(P.time, "time", lambda: t + 24.2): self.assertEqual(go(1), 200)
    def test_perfect_listener(self): r = self.run_all(lambda t: "a" if t["a"] == P.KINDS[t["kind"]][0] else "b"); self.assertEqual((r["clear"], r["repeats_same"], r["clips_valid_if_trained_listener"]), (12, 4, True)); self.assertEqual(set(r["chose_first"].values()), {6})
    def test_always_a_fails(self): r = self.run_all(lambda t: "a"); self.assertEqual((r["clear"], r["repeats_same"], r["clips_valid_if_trained_listener"]), (6, 0, False))
    def test_real_clips_match(self):
        if not (P.CLIPS / "clips.json").is_file(): self.skipTest("clips not made")
        L = json.loads((P.CLIPS / "clips.json").read_text()); self.assertEqual(sorted(map(int, L)), N)
        for n, I in L.items():
            Y = [sf.read(P.CLIPS / f"{n}_{w}.wav")[0] for w in I]; self.assertEqual(len({len(y) for y in Y}), 1); r = [float(np.sqrt(np.mean(y * y))) for y in Y]; self.assertLess(max(r) / min(r), 1.12); self.assertLess(max(np.abs(y).max() for y in Y), .95); self.assertGreaterEqual(I["right"]["changes"], 1 if n == "11" else 2)  # 11 is only 13 s long, see PLAN.md
            [self.assertGreater(I["right"]["on_chord"] - I[w]["on_chord"], .25) for w in ("half", "far")]
if __name__ == "__main__": unittest.main()
