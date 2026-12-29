"""Controls on the practice hums. python tools/hum_controls.py run PART OF | score"""
from hum_hand_over import *
from reader_transfer_lite import half_window
if __name__ == "__main__" and sys.argv[1] == "run":
    for k in keys()[int(sys.argv[2])::int(sys.argv[3])]:
        d = O / k; p = d / "controls.json"
        if p.is_file(): continue
        q = json.loads((d / "component1_report.json").read_text()); s = q["private"]
        from math import gcd; from scipy.signal import resample_poly
        x, sr = sf.read(d / "input.wav", always_2d=True); x = x[:, int(np.argmax((x ** 2).mean(0)))]; g = gcd(sr, H.SR); n = round(len(x) * H.SR / sr); y = resample_poly(x, H.SR // g, sr // g); y = np.pad(y, (0, max(0, n - len(y))))[:n]; y = y * min(1., .98 / np.abs(y).max()); T = np.array(s["inside_notes"]); a = np.array(s["read_before"]).reshape(-1, 3); c = {z["at"]: (-z["softer_db"] / 18 if z["side"] == "before" else z["softer_db"] / 12) for z in q["changes"]}; kn = np.array([c.get(round(float(v), 3), 0.) for v in T[:, 0]]); e = H.errors(a, T); one = np.where(np.abs(e) < 1, -np.sign(e) * .5 * (np.abs(e) > .025), 0); r = dict(before=a.tolist(), component=s["read_after"], wrong_places=H.next_reader(y * H.gain(np.random.default_rng(0).permutation(kn), T[:, 0], n)).tolist(), no_loop=H.next_reader(y * H.gain(one, T[:, 0], n)).tolist(), half_window=half_window(y, H.SR)); p.write_text(json.dumps(r))
