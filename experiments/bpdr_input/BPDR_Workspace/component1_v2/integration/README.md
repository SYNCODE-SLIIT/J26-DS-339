# Put Component 1 into the shared demo

1. Copy `bpdr.py` over `pp1_demo/adapters/bpdr.py`. Nobody else's file changes.
2. The shared demo's Python also needs `praat-parselmouth` (already in its list).
3. Start the demo as before.

If the saved clip is refused (talking, too few notes), the connector hands the original on and gives the reason, so the demo does not stop. Only an unreadable file stops it.

**Text on the shared page:** the panel "Vocal assessment" still says "ExtraTrees", "proposes small corrections in cents" and "forwarded unchanged". Those words describe the old version. They are fixed text in `renderPraveen()` in `pp1_demo/web/app.js`; its owner should update them when the connector is installed. The connector leaves the old charts and tree count empty.

**Checked** in a separate copy of the shared demo (branch `origin/main`, commit 2704fa9), with the demo's own Python: six of the demo's own clips (6 to 20 s) went through all stages, and the panel opened without script errors. It is **not installed** in the real demo.

**A fault in the shared demo, not in this component:** on Windows a run can stop with `PermissionError ... manifest.tmp -> manifest.json`, because the page reads the status file while the demo replaces it (`save()` in `orchestrator.py`). It happened in one page run of the copy. Running again usually helps; trying the replace a few times in `save()` would fix it. That file belongs to the demo's owner.

**Version 2.0 only:** the connector also returns `listening_audio`, `steadied` and `pitch_changed`. The shared page should play `listening_audio` to people; `accepted_audio` has short cuts that people can hear. Not yet tried in a copy of the shared demo with 2.0.
