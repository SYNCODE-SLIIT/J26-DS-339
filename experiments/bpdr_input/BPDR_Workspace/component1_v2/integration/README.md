# Put Component 1 into the shared demo

1. Copy `bpdr.py` over `pp1_demo/adapters/bpdr.py`. Nobody else's file changes.
2. The shared demo's Python also needs `praat-parselmouth` (already in its list) and, for version 2, **`pyworld`** (not in its list, checked 29 December). Without `pyworld` the component still runs, but no note is held steady; only a warning says so. So since 29 December this connector stops with a clear message if `pyworld` is missing.
3. Start the demo as before.

**Changed on 28 December:** the plain recording is never handed on. A clip taken for talking is repaired all the same. A clip with no voice, fewer than three notes, more than 20 seconds, or a fault during the check stops the run, and the reason is shown. So try every demo clip before the demo. This new behaviour is tested here, not yet in a copy of the shared demo.

**Text on the shared page:** the panel "Vocal assessment" still says "ExtraTrees", "proposes small corrections in cents" and "forwarded unchanged". Those words describe the old version. They are fixed text in `renderPraveen()` in `pp1_demo/web/app.js`; its owner should update them when the connector is installed. The connector leaves the old charts and tree count empty.

**Checked** in a separate copy of the shared demo (branch `origin/main`, commit 2704fa9), with the demo's own Python: six of the demo's own clips (6 to 20 s) went through all stages, and the panel opened without script errors. It is **not installed** in the real demo.

**A fault in the shared demo, not in this component:** on Windows a run can stop with `PermissionError ... manifest.tmp -> manifest.json`, because the page reads the status file while the demo replaces it (`save()` in `orchestrator.py`). It happened in one page run of the copy. Running again usually helps; trying the replace a few times in `save()` would fix it. That file belongs to the demo's owner.

**Version 2.0 only:** the connector also returns `listening_audio`, `steadied` and `pitch_changed`. The shared page should play `listening_audio` to people; `accepted_audio` has short cuts that people can hear. Checked on 29 December: this connector (2.4) and then Vishwa's live adapter from `origin/main` ran on one practice hum, 16 notes read. The same day the whole demo ran with 2.4 in a separate copy: 12 of 12 clips finished every stage. `../../team_demo/Start-Team-Demo.ps1` builds and starts that copy. The connector now also gives the listening sound as `preview`, so the shared page can play it.
