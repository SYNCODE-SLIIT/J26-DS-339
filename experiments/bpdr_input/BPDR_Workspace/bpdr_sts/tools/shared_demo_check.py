"""Our component in its slot of a SCRATCH copy of the shared demo (nobody's files are changed). Beats and key are given here, as the shared demo takes them from saved data.
python tools/shared_demo_check.py COPY_FOLDER INPUT.wav OUT.json"""
import json, os, shutil, sys
from pathlib import Path
COPY, SRC, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve(); R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(COPY), str(COPY / "src")]                        # their code first, from the copy only
sys.path.append(str(R.parents[3] / "pp1_demo/.venv/Lib/site-packages"))      # only for the MIDI package this folder lacks
os.environ["COMPONENT1_HOME"] = str(R.parent / "component1")            # before the adapter is loaded
import soundfile as sf
from pp1_demo import orchestrator as O
import melody_understanding; assert str(COPY) in melody_understanding.__file__
OURS = O.bpdr.predict      # the copy holds component1/integration/bpdr.py as its adapter
def context(_):
    d = sf.info(SRC).duration; n = 16 * 4; b = max(d / n, .3); beats = [dict(start_s=i * b, end_s=(i + 1) * b, beat_index=i, bar_number=i // 4, beat_position=i % 4 + 1, meter=4) for i in range(n)]
    return dict(track_id="track_1", audio_path=str(SRC), duration_s=d, crop_offset_s=0., context_start_s=0., context_end_s=n * b, visible_start_s=0., notes=[], beats=beats, display_notes=[], display_beats=beats, key=dict(tonic_pc=0, mode="major"), reference_pc=0, reference_key="C major", genre="pop", genres=["pop"], genre_source="test", bpm=60 / b, files={}, audio_sha256="test")
O.context = context; O.verify_audio = lambda c: None; res = {}
for name, ours in (("their own hand-over: recording as it is", False), ("our component", True)):
    O.bpdr.predict = OURS if ours else (lambda s, f: dict(accepted_audio=str(s), reason=""))
    folder, run = O.new_run("track_1"); run = (O.execute(folder, run) or run) if True else run; run = json.loads((folder / "manifest.json").read_text()); res[name] = dict(status=run["status"], stages={k: v["status"] for k, v in run["stages"].items()}, error=[v.get("error") for v in run["stages"].values() if v.get("error")], warnings=[w[:90] for w in run["warnings"]], notes=len(run["vishwa"]["notes"]), chords=[len(run["pasan"]["chords"]), len(run["rahul"]["chords"])], combined=(folder / "combined.wav").is_file(), classes={k: v["predicted_classes"] for k, v in run["vishwa"]["pilot_models"].items()}, hop_s=256 / 22050, folder=str(folder))
OUT.write_text(json.dumps(res)); print(json.dumps({k: {a: b for a, b in v.items() if a not in ("classes", "folder")} for k, v in res.items()}, indent=1)); c = list(res.values()); print("learned classes that stay the same:", {k: round(sum(a == b for a, b in zip(c[0]["classes"][k], c[1]["classes"][k])) / len(c[0]["classes"][k]), 3) for k in c[0]["classes"]})
