import json, sys
from pathlib import Path
import numpy as np, pytest, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import hand_over as H

def test_gain_only_touches_the_chosen_side():
    n = 4 * H.SR; g = H.gain(np.array([-1., 0., 1.]), np.array([1., 2., 3.]), n); t = np.arange(n) / H.SR; db = 20 * np.log10(g)
    assert abs(db[np.searchsorted(t, .95)] + 18) < .1 and abs(db[np.searchsorted(t, 3.035)] + 12) < .1
    assert np.all(db[(t > 1.02) & (t < 2.98)] == 0) and np.all(db[t < .89] == 0) and db.max() <= 0

def test_errors_sign_and_missing():
    e = H.errors(np.array([[1.04, .3, 60], [1.95, .3, 62]]), np.array([[1., .5, 60.], [2., .5, 62.], [3., .5, 64.]])); assert np.allclose(e, [.04, -.05, 1.])

def test_shape_goes_back_when_it_does_not_help():
    x = np.ones(3 * H.SR); T = np.array([[1., .5, 60.], [2., .5, 62.]]); y, k, a, b = H.shape(x, T, lambda z: np.array([[1.1, .5, 60], [2.1, .5, 62]])); assert (y == x).all() and not k.any()

def test_shape_follows_a_reader_that_reacts():
    T = np.array([[1., .5, 60.]]); f = lambda z: np.array([[1.08 - .06 * (1 - z[int(.95 * H.SR)]), .5, 60]]); y, k, a, b = H.shape(np.ones(2 * H.SR), T, f); assert k[0] < 0 and abs(b[0, 0] - 1) < .05 < abs(a[0, 0] - 1)

@pytest.fixture
def hum(monkeypatch):
    monkeypatch.setattr(H, "inside_notes", lambda x, sr: (np.array([[.5, .4, 60.], [1., .4, 62.], [1.5, .4, 64.]]), dict(kind="humming")))
    return lambda z: np.array([[.5, .4, 60], [1.08 - .06 * (1 - abs(z[int(.95 * H.SR)]) / .5), .4, 62], [1.5, .4, 64]])

@pytest.mark.parametrize("sr", [22050, 44100, 48000, 16000])
def test_same_length_rate_and_report(tmp_path, hum, sr):
    n = int(2.5 * sr) + 7; sf.write(tmp_path / "a.wav", np.full((n, 2), .5), sr); q = H.prepare(tmp_path / "a.wav", tmp_path / "o", hum); i = sf.info(q["accepted_audio"])
    assert i.samplerate == 22050 and i.channels == 1 and abs(i.frames / 22050 - n / sr) <= 1 / 22050 and q["handoff_status"] in ("ACCEPT_PREPARED", "ACCEPT_UNCHANGED")
    assert json.loads((tmp_path / "o/component1_report.json").read_text())["pitch_changed"] is False

def test_broken_reader_hands_over_the_recording(tmp_path, hum):
    sf.write(tmp_path / "a.wav", np.full(3 * 22050, .5), 22050)
    def bad(z): raise RuntimeError
    q = H.prepare(tmp_path / "a.wav", tmp_path / "o", bad); assert q["handoff_status"] == "ACCEPT_UNCHANGED" and np.allclose(sf.read(q["accepted_audio"])[0], .5, atol=1e-3)

def test_refusals(tmp_path, monkeypatch):
    f = tmp_path / "a.wav"; go = lambda: H.prepare(f, tmp_path / "o")
    f.write_bytes(b"no sound"); assert go()["handoff_status"] == "TECHNICAL_FAILURE"
    sf.write(f, np.zeros(3 * 22050), 22050); assert go()["handoff_status"] == "RERECORD_REQUIRED"
    sf.write(f, np.full(21 * 22050, .2), 22050); assert "20 seconds" in go()["message"]
    monkeypatch.setattr(H, "inside_notes", lambda x, sr: (np.zeros((9, 3)), dict(kind="speech"))); sf.write(f, np.full(3 * 22050, .2), 22050); q = go(); assert q["accepted_audio"] is None and "talking" in q["message"]

def test_singing_is_left_alone_and_reason_is_text(tmp_path, hum, monkeypatch):
    sf.write(tmp_path / "a.wav", np.full(3 * 22050, .5), 22050); assert H.prepare(tmp_path / "a.wav", tmp_path / "h", hum)["reason"] == ""
    monkeypatch.setattr(H, "inside_notes", lambda x, sr: (np.array([[.5, .4, 60.], [1., .4, 62.], [1.5, .4, 64.]]), dict(kind="singing"))); q = H.prepare(tmp_path / "a.wav", tmp_path / "s", hum)
    assert q["handoff_status"] == "ACCEPT_UNCHANGED" and not q["changes"] and np.allclose(sf.read(q["accepted_audio"])[0], .5, atol=1e-3) and isinstance(q["reason"], str)
