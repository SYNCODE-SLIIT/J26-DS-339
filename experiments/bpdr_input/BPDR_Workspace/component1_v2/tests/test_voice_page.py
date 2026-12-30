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
def test_a_knock_or_breath_is_not_a_syllable():
    from types import SimpleNamespace as N
    from voice_page import better as B
    x = np.sin(np.arange(3 * 22050) / 20) * .2; x[22050:2 * 22050] = np.random.default_rng(0).normal(0, .2, 22050); x[2 * 22050:] *= .01; t = np.arange(300) / 100; v = (t < 1) | (t >= 2); Q = [N(vowel_core_start_s=a, vowel_core_end_s=a + .2) for a in (.1, .4, .7, 1.4, 2.4)]
    assert B.only_voice(Q, x, t, v) == Q[:3]
def test_a_noisy_recording_is_asked_about_first(c):
    x = tune(); n = np.random.default_rng(0).normal(0, .25, len(x)); v = c.post("/api/record", content=W(x)).json(); assert not v["poor"]
    v = c.post("/api/record", content=W(np.clip(x * .3 + n, -1, 1))).json(); assert v["poor"]; w = c.post(f"/api/{v['id']}/anyway").json(); assert not w["poor"] and w["whole"] == v["whole"] and w["parts"] == v["parts"]
def test_no_tune_is_asked_about_and_never_stops_anybody(c, monkeypatch):
    from voice_page import app as A
    real = A.listen; sure = [.4]; monkeypatch.setattr(A, "listen", lambda *a, **k: dict(real(*a, **k), certain=sure[0])); v = c.post("/api/record", content=W(tune())).json(); assert v["vague"] and v["whole"]
    v = c.post(f"/api/{v['id']}/whole", content=W(tune())).json(); assert v["vague"] and v["whole"]; i = v['id']; v = c.post(f"/api/{i}/whole", content=W(tune())).json(); assert v["stopped"] and not v["whole"] and c.post(f"/api/{i}/finish").status_code == 400 and not (A.KEEP / i / "accepted.wav").is_file(); assert not c.post(f"/api/{i}/keep").json()["stopped"] and c.post(f"/api/{i}/finish").json()["found"]
    sure[0] = .9; v = c.post(f"/api/{i}/whole", content=W(tune())).json(); assert not v["vague"] and not v["whole"] and not v["stopped"]
    sure[0] = .4; v = c.post("/api/record", content=W(tune())).json(); v = c.post(f"/api/{v['id']}/keep").json(); assert not v["whole"]; f = c.post(f"/api/{v['id']}/finish").json(); assert f["found"] and A.UNSURE in f["warnings"]
def test_the_page_uses_the_meant_notes(c, monkeypatch):
    from voice_page import app as A
    seen = []; real = A.prepare; monkeypatch.setattr(A, "prepare", lambda *a, **k: seen.append(k["notes"]) or real(*a, **k)); v = c.post("/api/record", content=W(tune())).json(); c.post(f"/api/{v['id']}/keep"); c.post(f"/api/{v['id']}/finish"); assert seen == ["meant"]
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
    asked = []; real = A.prepare; monkeypatch.setattr(A, "prepare", lambda *a, **k: asked.append(1) or real(*a, **k)); i = c.post("/api/record", content=(S / "sung.wav").read_bytes()).json()["id"]; o = c.post(f"/api/{i}/options").json()["options"]; assert o[:2] == ["Your recording, in tune and natural", "Your recording, clearly in tune"] and o[-1] == "Your recording, only cleaned"; d = A.KEEP / i; first, n = (d / "accepted.wav").read_bytes(), sf.info(d / "current.wav").frames; heard = set()
    for k in range(len(o)):
        c.post(f"/api/{i}/pick", json={"n": k}); f = c.post(f"/api/{i}/finish").json(); heard.add((d / "voice.wav").read_bytes()); assert f["found"] and len(f["notes"]) == 2 and min(f["notes"]) >= 3 and all(sf.info(d / f"heard_{q}.wav").frames == n for q in ("raw", "sent")) and not f["changed"] and (d / "accepted.wav").read_bytes() == first and sf.info(d / "voice.wav").frames == n and json.loads((d / "voice_page_report.json").read_text())["same_timing"]
    assert len(heard) == len(o) and len(asked) == 1
@need
def test_an_old_pick_is_forgotten_when_the_tune_changes(c):
    import voice_page.app as A
    i = c.post("/api/record", content=(S / "mixed.wav").read_bytes()).json()["id"]; c.post(f"/api/{i}/keep"); c.post(f"/api/{i}/options"); c.post(f"/api/{i}/pick", json={"n": 0}); c.post(f"/api/{i}/finish"); d = A.KEEP / i; old, voice = (d / "accepted.wav").read_bytes(), (d / "voice.wav").read_bytes()
    c.post(f"/api/{i}/whole", content=(S / "tune.wav").read_bytes()); assert not (d / "voice.wav").exists() and not (d / "accepted.wav").exists() and c.post(f"/api/{i}/pick", json={"n": 0}).status_code == 400
    c.post(f"/api/{i}/finish"); assert (d / "accepted.wav").read_bytes() != old and (d / "voice.wav").read_bytes() == (d / "clean.wav").read_bytes() != voice
def refuses(monkeypatch):
    import voice_page.app as A
    monkeypatch.setattr(A, "prepare", lambda s, f, **k: dict(accepted_audio=None, handoff_status="RERECORD_REQUIRED", reason="This sounds like talking. Please sing or hum the tune.", warnings=[])); return A
def test_no_tune_found_asks_once_then_says_so(c, monkeypatch):
    A = refuses(monkeypatch); i = c.post("/api/record", content=W(tune())).json()["id"]; r = c.post(f"/api/{i}/options").json(); assert r["ask"] and "talking" in r["why"]
    c.post(f"/api/{i}/fine"); assert "ask" not in c.post(f"/api/{i}/options").json(); f = c.post(f"/api/{i}/finish").json(); assert not f["found"] and "clear tune" in f["warnings"][0]
    assert c.get(f"/api/{i}/voice.wav").content[:4] == b"RIFF" and c.get(f"/api/{i}/accepted.wav").status_code == 404      # nothing plain is ever handed on
def says(monkeypatch):
    """a stand-in for Component 1 that writes a different file for the two versions"""
    import voice_page.app as A
    calls = []
    def p(s, d, notes="", sure=False):
        calls.append((notes, sure)); x = A.read(Path(s)); [A.write(Path(d) / f"{n}.wav", x * (.5 if notes == "sung" else .8)) for n in ("accepted", "listen", "clean")]; (Path(d) / "component1_report.json").write_text("{}"); return dict(accepted_audio="x", handoff_status="ACCEPT_PREPARED", reason="", warnings=[], steadied=[1], notes_used=notes or "meant", other_version=2)
    monkeypatch.setattr(A, "prepare", p); return A, calls
def test_another_version_is_a_new_repaired_file(c, monkeypatch):
    A, calls = says(monkeypatch); i = c.post("/api/record", content=W(tune())).json()["id"]; d = A.KEEP / i; assert c.post(f"/api/{i}/other").status_code == 400; f = c.post(f"/api/{i}/finish").json(); assert f["other"] and f["repaired"]; one = (d / "accepted.wav").read_bytes(); plain = (d / "current.wav").read_bytes()
    c.post(f"/api/{i}/other"); assert not (d / "accepted.wav").exists(); f = c.post(f"/api/{i}/finish").json(); two = (d / "accepted.wav").read_bytes(); assert calls[-1][0] == "sung" and len({one, two, plain}) == 3 and f["other"]; c.post(f"/api/{i}/other"); f = c.post(f"/api/{i}/finish").json(); assert calls[-1][0] == "meant" and not f["other"] and (d / "accepted.wav").read_bytes() == one
def test_a_false_start_is_silenced_in_place(c, monkeypatch):
    A, calls = says(monkeypatch); x = np.concatenate([tune(n=5), np.zeros(int(.9 * 22050)), tune()]); v = c.post("/api/record", content=W(x)).json(); i = v["id"]; assert abs(v["again"][0] - 2.25) < .15 and abs(v["again"][1] - 3.15) < .15; w = c.post(f"/api/{i}/again").json(); assert w["again"] is None and w["seconds"] == v["seconds"]; y = A.read(A.KEEP / i / "current.wav"); assert np.abs(y[: int(3 * 22050)]).max() == 0 and np.allclose(y[int(3.3 * 22050):], x[int(3.3 * 22050):], atol=1e-3); assert np.abs(A.first_take(A.KEEP / i)[: 22050]).max() == 0; assert c.post(f"/api/{i}/again").status_code == 400
    j = c.post("/api/record", content=W(x)).json()["id"]; assert c.post(f"/api/{j}/one").json()["again"] is None and np.abs(A.read(A.KEEP / j / "current.wav")[: 22050]).max() > .1
def test_a_fault_is_not_called_clear(c, monkeypatch):
    import voice_page.app as A
    def p(s, f, **k): [A.write(Path(f) / f"{n}.wav", A.read(Path(s))) for n in ("accepted", "listen", "clean")]; return dict(accepted_audio="x", handoff_status="ACCEPT_UNCHANGED", reason="The next part could not be asked", warnings=[])
    monkeypatch.setattr(A, "prepare", p); i = c.post("/api/record", content=W(tune())).json()["id"]; assert "ask" not in c.post(f"/api/{i}/options").json(); f = c.post(f"/api/{i}/finish").json(); assert f["broken"] and not f["found"] and not f["repaired"] and "our side" in f["warnings"][0] and c.get(f"/api/{i}/accepted.wav").status_code == 404
def test_two_questions_at_most(c, monkeypatch):
    import voice_page.app as A
    A2, calls = says(monkeypatch); monkeypatch.setattr(A.takes, "look", lambda x, sr=22050: dict(again=[1., 1.5], cut=True)); monkeypatch.setattr(A.find, "unclear", lambda x, sr: dict(share=.2, parts=[(3., 4.)])); x = np.r_[tune(), tune(), tune(), tune(), tune(), tune()][: 20 * 22050]
    v = c.post("/api/record", content=W(x)).json(); i = v["id"]; assert v["cut"]; v = c.post(f"/api/{i}/finished").json(); assert not v["cut"] and v["again"]; v = c.post(f"/api/{i}/one").json(); assert not v["again"] and not v["parts"] and not v["whole"]; assert c.post(f"/api/{i}/finish").json()["found"]
def test_both_players_are_equally_loud(c, monkeypatch):
    A, calls = says(monkeypatch); i = c.post("/api/record", content=W(tune() * .1)).json()["id"]; c.post(f"/api/{i}/finish"); A.write(A.KEEP / i / "voice.wav", tune()); c.post(f"/api/{i}/finish"); r = [A.B.loud(A.read(A.KEEP / i / f"{n}.wav")) for n in ("first", "voice")]; assert abs(20 * np.log10(r[0] / r[1])) < 1 and c.get(f"/api/{i}/first.wav").status_code == 200
def test_no_question_about_a_plain_tune(c): v = c.post("/api/record", content=W(tune())).json(); assert v["again"] is None and not v["cut"]
def test_time_ran_out_in_a_note(c):
    x = np.concatenate([tune(), tune(3), tune(-2), tune(5), tune(1), tune(2)])[: int(43.9 * .45 * 22050)]; v = c.post("/api/record", content=W(x)).json(); assert v["cut"]; assert not c.post(f"/api/{v['id']}/finished").json()["cut"]; assert not c.post("/api/record", content=W(np.r_[x[: 18 * 22050], np.zeros(2 * 22050)])).json()["cut"]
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
    from voice_page import join as J
    h, r = sf.read(S / 'hum.wav'); sf.write(S / 'hum_after.wav', np.r_[np.zeros(int(J.LEAD * r)), h], r)      # the person hums when the bit they hear has stopped; the microphone is open before that
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", f"--use-file-for-fake-audio-capture={(S / 'hum_after.wav').as_posix()}", "--autoplay-policy=no-user-gesture-required"]); g = b.new_page(viewport=dict(width=390, height=844)); bad = []; g.on("pageerror", lambda e: bad.append(str(e))); g.goto(URL); shot = lambda n: g.screenshot(path=str(S / f"{n}.png")); shot("1_start")
        g.set_input_files("#file", str(S / "mixed.wav")); g.wait_for_selector("#part:not([hidden])", timeout=90000); shot("2_part"); g.click("#go"); g.wait_for_selector("#go.on", timeout=15000); g.wait_for_timeout(int(1000 * (sf.info(S / "hum.wav").duration - 12)) + 300); g.click("#go"); g.wait_for_selector("#check:not([hidden]),#oops:not([hidden])", timeout=90000); shot("3_check"); assert g.is_visible("#check"), g.inner_text("main")
        g.click("#use"); g.wait_for_selector("#choose:not([hidden])", timeout=150000); shot("6_choose"); g.click("#list .one:last-child button"); g.wait_for_selector("#ready:not([hidden])", timeout=150000); shot("4_ready"); assert "hum" in g.inner_text("#what") and "next step uses" in g.inner_text("#next1"); g.click("#dislike"); shot("4_wrong"); g.click("#nono"); g.click("#dislike"); g.click("#pic3"); g.wait_for_selector("#part:not([hidden])"); g.click("#toall"); g.wait_for_selector("#all:not([hidden])"); shot("5_whole"); g.click("#fine2"); g.wait_for_selector("#choose:not([hidden])", timeout=150000); g.click("#list .yes"); g.wait_for_selector("#ready:not([hidden])", timeout=150000); g.click("#first"); g.wait_for_selector("#busy:not([hidden])"); g.wait_for_selector("#ready:not([hidden])", timeout=150000); assert "own" in g.inner_text("#what"); g.click("#forget"); g.wait_for_selector("#start:not([hidden])"); assert "deleted" in g.inner_text("#time"); assert g.evaluate("document.documentElement.scrollWidth<=innerWidth") and not bad; b.close()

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
        b = p.chromium.launch(channel="msedge"); g = b.new_page(viewport=dict(width=390, height=844)); bad = []; g.on("pageerror", lambda e: bad.append(str(e))); g.goto(URL); g.set_input_files("#file", str(S / "read.wav")); g.wait_for_selector("#all:not([hidden])", timeout=90000); assert not g.is_visible("#ideas"); g.goto(URL + "/?ideas")
        g.set_input_files("#file", str(S / "read.wav")); g.wait_for_selector("#all:not([hidden])", timeout=90000); g.click("#ideas"); g.wait_for_selector("#choose:not([hidden])", timeout=150000); assert g.locator("#list .one").count() == 4; g.screenshot(path=str(S / "10_ideas.png"), full_page=True); g.click("#more"); g.wait_for_function("document.querySelector('#list').innerText.includes('Idea 4') && !document.querySelector('#choose').hidden", timeout=150000); assert not g.is_visible("#more")
        g.click("#list .yes"); g.wait_for_selector("#ready:not([hidden])", timeout=150000); assert "Idea 4" in g.inner_text("#what"); g.click("#forget"); g.wait_for_selector("#start:not([hidden])"); assert not bad; b.close()

@pytest.mark.skipif(not URL, reason="needs the running page")
def test_pretend_noisy_room_on_the_page():
    from playwright.sync_api import sync_playwright
    x = tune(); sf.write(S / "noisy.wav", np.clip(x * .3 + np.random.default_rng(0).normal(0, .25, len(x)), -1, 1), 22050)
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge"); g = b.new_page(viewport=dict(width=390, height=844)); bad = []; g.on("pageerror", lambda e: bad.append(str(e))); g.goto(URL); g.set_input_files("#file", str(S / "noisy.wav")); g.wait_for_selector("#poor:not([hidden])", timeout=60000); g.screenshot(path=str(S / "11_poor.png")); g.click("#pooragain"); g.wait_for_selector("#start:not([hidden])")
        g.set_input_files("#file", str(S / "noisy.wav")); g.wait_for_selector("#poor:not([hidden])", timeout=60000); g.click("#poorok"); g.wait_for_function("document.querySelector('#poor').hidden && document.querySelector('#busy').hidden", timeout=90000); assert not g.is_visible("#oops"); assert not bad; b.close()


def test_natural_voice_and_tones():
    from voice_page import natural as N
    x = tune(); T = np.array([[.1, .5, 60.], [.7, .5, 62.], [1.3, .5, 64.]]); y = N.moved(x, T); assert len(y) == len(x) and np.isfinite(y).all(); assert np.array_equal(N.moved(x, np.zeros((0, 3))), x)
    z = N.pleasant(x, T); assert len(z) == len(x) and np.abs(z).max() <= .94
    q = N.tones(T, len(x)); assert len(q) == len(x) and np.abs(q).max() <= 1 and np.abs(q[int(.62 * N.SR): int(.69 * N.SR)]).max() < 1e-9 and np.abs(q[int(.2 * N.SR): int(.5 * N.SR)]).max() > .05; assert not N.tones(np.zeros((0, 3)), 100).any()


def test_a_known_spoken_part_is_asked_for_not_the_whole_tune(monkeypatch):
    import voice_page.app as A
    monkeypatch.setattr(A, "listen", lambda x, n: dict(notes=np.zeros((9, 3)), certain=.3)); x = tune()
    s = dict(parts=[[1., 2.]], whole=False, began=0, log=[]); A.no_tune(s, x); assert s["parts"] == [[1., 2.]] and not s["whole"] and not s["vague"]
    s = dict(parts=[], whole=False, began=0, log=[]); A.no_tune(s, x); assert s["whole"] and s["vague"]
