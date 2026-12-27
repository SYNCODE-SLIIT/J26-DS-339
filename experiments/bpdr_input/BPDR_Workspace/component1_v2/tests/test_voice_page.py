"""TUNE_SOUNDS=<folder from make_sounds.py> python -m pytest tests (needs the server's Python packages; the browser test needs Playwright and TUNE_URL)"""
import io, os, sys
from pathlib import Path
import numpy as np, pytest, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
S = Path(os.environ.get("TUNE_SOUNDS", "missing")); W = lambda x, sr=22050: (lambda b: (sf.write(b, x, sr, format="WAV"), b.getvalue())[1])(io.BytesIO())
URL = os.environ.get("TUNE_URL")
need = pytest.mark.skipif(not (S / "mixed.wav").is_file(), reason="no test sounds")

@pytest.fixture()
def c(tmp_path, monkeypatch):
    from starlette.testclient import TestClient
    from voice_page import app as A
    monkeypatch.setattr(A, "KEEP", tmp_path); return TestClient(A.app)
def tune(shift=0., n=8): r = np.random.default_rng(1); m = [60, 64, 62, 67, 65, 60, 69, 64][:n]; t = np.arange(int(.45 * 22050)) / 22050; return np.concatenate([np.sin(2 * np.pi * 440 * 2 ** ((k + shift - 69) / 12) * t) * .2 * np.minimum(1, np.minimum(t, .45 - t) * 30) for k in m])
def test_silence_and_not_a_sound(c): assert c.post("/api/record", content=W(np.zeros(44100))).status_code == 400 and c.post("/api/record", content=b"x").status_code == 400
def test_gone(c): assert c.post("/api/0123456789abcdef/keep").status_code == 400 and c.get("/api/0123456789abcdef/input.wav").status_code == 400
def test_join_finds_height_and_place():
    from voice_page import join as J
    x = tune(); lead = x[: int(2.5 * 22050)]; q = J.locate(lead, np.r_[np.zeros(6000), tune(-5)]); assert q["ok"] and abs(q["shift"] + 5) < .3 and abs(q["entry"] - 6000 / 22050 - 2.5) < .15
def test_a_late_start_is_fine():
    from voice_page import join as J
    x = tune()
    for w in (0, 2, 4): r = J.join(x, (2.5, 3.2), np.r_[np.random.default_rng(0).normal(0, .0003, w * 22050), tune(-5)]); assert r["ok"] and abs(r["entry"] + r["waited"] - w - 2.5) < .2
@need
def test_a_near_miss_is_played_as_unsure(c):
    x, sr = sf.read(S / "hum.wav"); v = c.post("/api/record", content=(S / "mixed.wav").read_bytes()).json(); r = c.post(f"/api/{v['id']}/hum", content=W(x[int(.15 * sr):-12 * sr])).json(); assert r["ok"] and not r["sure"]
@need
def test_read_words_are_sung_on_the_hum(c):
    import voice_page.app as A
    v = c.post("/api/record", content=(S / "read.wav").read_bytes()).json(); i = v["id"]; assert v["whole"]; c.post(f"/api/{i}/whole", content=(S / "tune.wav").read_bytes()); o = c.post(f"/api/{i}/options").json()["options"]; assert len(o) >= 2 and o[-1] == "Only your hum"
    from component1.handover import next_reader, listen
    y = sf.read(A.KEEP / i / "better_0.wav")[0]; assert 3 < len(y) / 22050 <= 20; got = next_reader(y); want = listen(sf.read(A.KEEP / i / "current.wav")[0])["notes"][:, 2]; near = np.mean([min(abs((g - w + 6) % 12 - 6) for w in want) <= .6 for g in got[:, 2]]); assert near > .7
    c.post(f"/api/{i}/pick", json={"n": 0}); f = c.post(f"/api/{i}/finish").json(); assert f["changed"] and "words" in f["better"] and f["words"] and f["found"]; h, a = sf.read(A.KEEP / i / "current.wav")[0], sf.read(A.KEEP / i / "accepted.wav")[0]; assert abs(len(h) - len(a)) <= 1 and (A.KEEP / i / "voice.wav").read_bytes() == (A.KEEP / i / "better_0.wav").read_bytes(); c.post(f"/api/{i}/pick", json={"n": len(o) - 1}); keep = (A.KEEP / i / "accepted.wav").read_bytes(); assert not c.post(f"/api/{i}/finish").json()["words"] and (A.KEEP / i / "accepted.wav").read_bytes() == keep; assert c.post(f"/api/{i}/pick", json={"n": 9}).status_code == 400
@need
def test_ideas_for_somebody_who_cannot_hum(c):
    import voice_page.app as A
    v = c.post("/api/record", content=(S / "read.wav").read_bytes()).json(); i = v["id"]; assert v["spoken"]; o = c.post(f"/api/{i}/ideas").json(); assert o["options"] == ["Idea 1", "Idea 2", "Idea 3", "Your recording, only cleaned"] and o["more"]; one = (A.KEEP / i / "better_0.wav").read_bytes(); assert one != (A.KEEP / i / "better_1.wav").read_bytes()
    q = c.post(f"/api/{i}/ideas").json(); assert q["options"][0] == "Idea 4" and not q["more"] and one != (A.KEEP / i / "better_0.wav").read_bytes(); assert c.post(f"/api/{i}/ideas").status_code == 400
    c.post(f"/api/{i}/pick", json={"n": 1}); f = c.post(f"/api/{i}/finish").json(); assert f["changed"] and not f["words"] and f["better"] == "Idea 5" and abs(sf.info(A.KEEP / i / "accepted.wav").duration - sf.info(A.KEEP / i / "voice.wav").duration) < .01; c.post(f"/api/{i}/pick", json={"n": 3}); g = c.post(f"/api/{i}/first").json(); f = c.post(f"/api/{i}/finish").json(); assert not f["changed"] and not f["better"]
@need
def test_no_ideas_for_singing(c): i = c.post("/api/record", content=(S / "sung.wav").read_bytes()).json()["id"]; assert c.post(f"/api/{i}/ideas").status_code == 400
@need
def test_the_choice_changes_only_what_people_hear(c, monkeypatch):
    import json, voice_page.app as A
    asked = []; real = A.prepare; monkeypatch.setattr(A, "prepare", lambda *a: asked.append(1) or real(*a)); i = c.post("/api/record", content=(S / "sung.wav").read_bytes()).json()["id"]; o = c.post(f"/api/{i}/options").json()["options"]; assert o[0] == "Your recording, clearly in tune" and o[-1] == "Your recording, only cleaned"; d = A.KEEP / i; first, n = (d / "accepted.wav").read_bytes(), sf.info(d / "current.wav").frames; heard = set()
    for k in range(len(o)):
        c.post(f"/api/{i}/pick", json={"n": k}); f = c.post(f"/api/{i}/finish").json(); heard.add((d / "voice.wav").read_bytes()); assert f["found"] and not f["changed"] and (d / "accepted.wav").read_bytes() == first and sf.info(d / "voice.wav").frames == n and json.loads((d / "voice_page_report.json").read_text())["same_timing"]
    assert len(heard) == len(o) and len(asked) == 1
@need
def test_an_old_pick_is_forgotten_when_the_tune_changes(c):
    import voice_page.app as A
    i = c.post("/api/record", content=(S / "mixed.wav").read_bytes()).json()["id"]; c.post(f"/api/{i}/keep"); c.post(f"/api/{i}/options"); c.post(f"/api/{i}/pick", json={"n": 0}); c.post(f"/api/{i}/finish"); d = A.KEEP / i; old, voice = (d / "accepted.wav").read_bytes(), (d / "voice.wav").read_bytes()
    c.post(f"/api/{i}/whole", content=(S / "tune.wav").read_bytes()); assert not (d / "voice.wav").exists() and not (d / "accepted.wav").exists() and c.post(f"/api/{i}/pick", json={"n": 0}).status_code == 400
    c.post(f"/api/{i}/finish"); assert (d / "accepted.wav").read_bytes() != old and (d / "voice.wav").read_bytes() == (d / "clean.wav").read_bytes() != voice
def refuses(monkeypatch):
    import voice_page.app as A
    monkeypatch.setattr(A, "prepare", lambda s, f: dict(accepted_audio=None, handoff_status="RERECORD_REQUIRED", reason="This sounds like talking. Please sing or hum the tune.", warnings=[])); return A
def test_no_tune_found_asks_once_then_says_so(c, monkeypatch):
    A = refuses(monkeypatch); i = c.post("/api/record", content=W(tune())).json()["id"]; r = c.post(f"/api/{i}/options").json(); assert r["ask"] and "talking" in r["why"]
    c.post(f"/api/{i}/fine"); assert "ask" not in c.post(f"/api/{i}/options").json(); f = c.post(f"/api/{i}/finish").json(); assert not f["found"] and "clear tune" in f["warnings"][0]
    for n in ("accepted", "voice"): assert c.get(f"/api/{i}/{n}.wav").content[:4] == b"RIFF"
def test_in_tune_moves_a_flat_note_and_keeps_the_time():
    from voice_page import better as B
    from voice_page.join import pitch
    t = np.arange(int(.6 * 22050)) / 22050; x = np.concatenate([sum(np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * k * t) / k for k in range(1, 8)) * .1 * np.minimum(1, np.minimum(t, .6 - t) * 30) for m in (57., 58.65, 61., 62.48)]); T = np.array([[.6 * i, .6, m] for i, m in enumerate((57., 58.65, 61., 62.48))]); y = B.in_tune(x, T); assert len(y) == len(x) and np.abs(y).max() <= .94
    p = pitch(y) + 0; q = [np.nanmedian(p[int((.6 * i + .2) * 100): int((.6 * i + .5) * 100)]) for i in range(4)]; q = np.array(q) - q[0]; assert np.allclose(q[:3], [0, 2, 4], atol=.12) and abs(q[3] - 5.48) < .15
def test_join_refuses_other_tune():
    from voice_page import join as J
    x = tune(); assert J.join(x, (2.5, 3.5), x[::-1][: 60000].copy())["sound"] is None
@need
def test_sung_is_not_asked(c): v = c.post("/api/record", content=(S / "sung.wav").read_bytes()).json(); assert v["parts"] == [] and not v["whole"] and c.post(f"/api/{v['id']}/finish").json()["ok"]
@need
def test_hum_goes_in_and_file_is_ready(c):
    import voice_page.app as A
    v = c.post("/api/record", content=(S / "mixed.wav").read_bytes()).json(); i = v["id"]; assert len(v["parts"]) == 1 and c.post(f"/api/{i}/lead").json()["ok"]; r = c.post(f"/api/{i}/hum", content=(S / "hum.wav").read_bytes()).json(); assert r["ok"]
    a = v["parts"][0]; w = c.post(f"/api/{i}/use").json(); assert w["parts"] == [] and abs(w["seconds"] - (v["seconds"] + r["new"][1] - a[1])) < .1; assert c.post(f"/api/{i}/finish").json()["changed"]; keep = (A.KEEP / i / "current.wav").read_bytes(); f = c.post(f"/api/{i}/first").json(); assert abs(f["seconds"] - v["seconds"]) < .05 and not c.post(f"/api/{i}/finish").json()["changed"]; (A.KEEP / i / "current.wav").write_bytes(keep)
    y, sr = sf.read(A.KEEP / i / "accepted.wav"); assert sr == 22050 and y.ndim == 1 and len(y) / sr <= 20; assert c.delete(f"/api/{i}").json()["ok"] and not (A.KEEP / i).exists()
@need
def test_wrong_hum_fine_keep_whole_and_point(c):
    v = c.post("/api/record", content=(S / "mixed.wav").read_bytes()).json(); i = v["id"]; assert not c.post(f"/api/{i}/hum", content=W(tune())).json()["ok"] and c.post(f"/api/{i}/use").status_code == 400
    assert c.post(f"/api/{i}/fine").json()["parts"] == []; p = c.post(f"/api/{i}/choose", json={"at": 5}).json()["parts"]; assert p[0][0] < 5 < p[0][1]; assert c.post(f"/api/{i}/keep").json()["parts"] == []; assert c.post(f"/api/{i}/whole", content=W(tune())).json()["parts"] == []
@need
@pytest.mark.skipif(not URL, reason="no TUNE_URL")
def test_page_with_pretend_microphone():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", f"--use-file-for-fake-audio-capture={(S / 'hum.wav').as_posix()}", "--autoplay-policy=no-user-gesture-required"]); g = b.new_page(viewport=dict(width=390, height=844)); bad = []; g.on("pageerror", lambda e: bad.append(str(e))); g.goto(URL); shot = lambda n: g.screenshot(path=str(S / f"{n}.png")); shot("1_start")
        g.set_input_files("#file", str(S / "mixed.wav")); g.wait_for_selector("#part:not([hidden])", timeout=90000); shot("2_part"); g.click("#go"); g.wait_for_selector("#go.on", timeout=15000); g.wait_for_timeout(int(1000 * (sf.info(S / "hum.wav").duration - 12)) + 300); g.click("#go"); g.wait_for_selector("#check:not([hidden]),#oops:not([hidden])", timeout=90000); shot("3_check"); assert g.is_visible("#check"), g.inner_text("main")
        g.click("#use"); g.wait_for_selector("#choose:not([hidden])", timeout=150000); shot("6_choose"); g.click("#list .one:last-child button"); g.wait_for_selector("#ready:not([hidden])", timeout=150000); shot("4_ready"); assert "hum" in g.inner_text("#what"); g.click("#pic3"); g.wait_for_selector("#part:not([hidden])"); g.click("#toall"); g.wait_for_selector("#all:not([hidden])"); shot("5_whole"); g.click("#fine2"); g.wait_for_selector("#choose:not([hidden])", timeout=150000); g.click("#list .yes"); g.wait_for_selector("#ready:not([hidden])", timeout=150000); g.click("#first"); g.wait_for_selector("#busy:not([hidden])"); g.wait_for_selector("#ready:not([hidden])", timeout=150000); assert "own" in g.inner_text("#what"); g.click("#forget"); g.wait_for_selector("#start:not([hidden])"); assert "deleted" in g.inner_text("#time"); assert g.evaluate("document.documentElement.scrollWidth<=innerWidth") and not bad; b.close()

@need
@pytest.mark.skipif(not URL, reason="no TUNE_URL")
def test_pretend_reader_then_hum_on_the_page():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", f"--use-file-for-fake-audio-capture={(S / 'tune.wav').as_posix()}"]); g = b.new_page(viewport=dict(width=390, height=844)); bad = []; g.on("pageerror", lambda e: bad.append(str(e))); g.goto(URL)
        g.set_input_files("#file", str(S / "read.wav")); g.wait_for_selector("#all:not([hidden])", timeout=90000); g.screenshot(path=str(S / "7_ask.png")); g.click("#rec2"); g.wait_for_selector("#rec2.on"); g.wait_for_timeout(11500); g.click("#rec2"); g.wait_for_selector("#choose:not([hidden])", timeout=150000); g.screenshot(path=str(S / "8_choose.png")); assert g.locator("#list .one").count() >= 2 and "Your words" in g.inner_text("#list")
        g.click("#list .yes"); g.wait_for_selector("#ready:not([hidden])", timeout=150000); g.screenshot(path=str(S / "9_ready.png")); assert "words" in g.inner_text("#what") and g.is_visible("#tune") and "accepted" in g.get_attribute("#tune", "href") and "voice" in g.get_attribute("#after", "src"); g.click("#forget"); g.wait_for_selector("#start:not([hidden])"); assert not bad; b.close()

@pytest.mark.skipif(not URL, reason="needs the running page")
def test_pretend_reader_who_cannot_hum():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge"); g = b.new_page(viewport=dict(width=390, height=844)); bad = []; g.on("pageerror", lambda e: bad.append(str(e))); g.goto(URL)
        g.set_input_files("#file", str(S / "read.wav")); g.wait_for_selector("#all:not([hidden])", timeout=90000); g.click("#ideas"); g.wait_for_selector("#choose:not([hidden])", timeout=150000); assert g.locator("#list .one").count() == 4; g.screenshot(path=str(S / "10_ideas.png"), full_page=True); g.click("#more"); g.wait_for_function("document.querySelector('#list').innerText.includes('Idea 4') && !document.querySelector('#choose').hidden", timeout=150000); assert not g.is_visible("#more")
        g.click("#list .yes"); g.wait_for_selector("#ready:not([hidden])", timeout=150000); assert "Idea 4" in g.inner_text("#what"); g.click("#forget"); g.wait_for_selector("#start:not([hidden])"); assert not bad; b.close()
