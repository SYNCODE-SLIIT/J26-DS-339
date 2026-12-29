"""The team's newest shared demo with Component 1 2.4 in our slot, built in team_demo/copy. Nobody's files are changed; the copy may be deleted at any time.
python team_demo/build.py [branch, default origin/main]"""
import io, re, shutil, subprocess, sys, tarfile
from pathlib import Path
HERE = Path(__file__).resolve().parent; W = HERE.parent; REPO = W.parents[2]; COPY = HERE / "copy"; REF = sys.argv[1] if len(sys.argv) > 1 else "origin/main"
PARTS = ["pp1_demo", "src", "experiments/vishwa/checkpoints", "experiments/rahul/config.py", "experiments/rahul/src", "experiments/rahul/outputs", "experiments/pasan/checkpoints/phase3_temporal_transformer_weighted_latest.pt", "experiments/pasan/notebooks/03_phase3_transformer_development.ipynb"]
def swap(path, old, new):
    s = path.read_text(encoding="utf-8")
    if s.count(old) != 1: sys.exit(f"The shared demo has changed: {path.name} no longer has this text once: {old[:60]}")
    path.write_text(s.replace(old, new), encoding="utf-8", newline="\n")
PANEL = """function renderPraveen(){
  const p=run?.praveen,state=stageStatus('praveen');
  let html=header('Prepare the voice for the note reader.','Component 1 asks the melody reader what it hears, repairs only the notes it misreads, and asks again. What did not help is taken back.','LIVE MODEL');
  html+=io('The selected vocal waveform',`${selected?fmt(selected.duration_s):'—'} seconds · mono vocal excerpt`,'One sound file, same length and timing','Silent pauses, softer note changes, and misread notes held steady. No notes, key or beat are handed over.');
  if(!p)return html+empty(state==='running'?'Preparing the voice. This can take about a minute…':'Ready for the first model','The repaired sound appears here.');
  html+=`<div class="notice"><strong>${escapeHtml(p.message||p.handoff_status)}</strong><br>${escapeHtml(p.forwarded_audio||'')}${(p.warnings||[]).map(w=>'<br>'+escapeHtml(w)).join('')}</div>`;
  if(run.artifacts.repair_preview)html+=`<div class="chart-box"><div class="chart-title"><span>Repaired voice, for listening</span><small>Same repaired notes, without cuts</small></div><audio controls preload="metadata" src="${artifact(run.artifacts.repair_preview)}" aria-label="Play the repaired voice"></audio><p class="small muted" style="margin:14px 0 8px">The file for the next part. It has short cuts that people can hear.</p><audio controls preload="metadata" src="${artifact(run.artifacts.accepted)}" aria-label="Play the file for the next part"></audio></div>`;
  html+=`<div class="metrics-row">${metric((p.changes||[]).length,'note changes made softer')}${metric((p.steadied||[]).length,'notes held steady')}${metric(pct(p.chart?.voiced_fraction||0),'of the time with voice')}${metric('Same','length and timing')}</div>`;
  html+=details('Inspect what was changed',{version:p.model,status:p.handoff_status,changes:p.changes,steadied:p.steadied});
  return html;
}
"""
if COPY.exists():
    if not (COPY / ".built_by_component1").is_file(): sys.exit(f"{COPY} was not made by this script. Nothing was changed.")
    shutil.rmtree(COPY)
COPY.mkdir(); (COPY / ".built_by_component1").write_text(REF)
tarfile.open(fileobj=io.BytesIO(subprocess.run(["git", "archive", REF, *PARTS], cwd=REPO, check=True, capture_output=True).stdout)).extractall(COPY, filter="data")
D = COPY / "pp1_demo"; shutil.copy(W / "component1_v2/integration/bpdr.py", D / "adapters/bpdr.py")
swap(D / "config.py", "DATASET = ROOT / 'datasets/mtg-jamendo'", f"DATASET = Path({str(REPO / 'datasets/mtg-jamendo')!r})")                 # the clips are only read
swap(D / "orchestrator.py", "    temporary.replace(folder / 'manifest.json')", "    for i in range(40):\n        try: temporary.replace(folder / 'manifest.json'); break\n        except PermissionError:                     # Windows: the page is reading the file right now\n            if i == 39: raise\n            time.sleep(.05)")
js = D / "web/app.js"; s = js.read_text(encoding="utf-8"); a = s.index("function renderPraveen(){"); b = s.index("\nfunction ", a + 5) + 1; js.write_text(s[:a] + PANEL + s[b:], encoding="utf-8", newline="\n")
swap(js, "owner:'ExtraTrees'", "owner:'Component 1, version 2.4'"); swap(js, "output:'Accepted audio + repair proposal'", "output:'Repaired audio, same length'")
print("Built from", REF, subprocess.run(["git", "log", "-1", "--format=%h %ad", "--date=short", REF], cwd=REPO, capture_output=True, text=True).stdout.strip())
