# Demo checklist, 31 December

> **Older checklist (note of 29 December).** `Show-Panel.ps1` now opens the page on port 8530 and the new 15 slides; the sounds are on slide 5. Use `Panel_Talk_January_2027.md`. The old app on 8525 still starts with `bpdr_sts/Run-Review.ps1`; the old slides are in `bpdr_sts/archive_2026-12-29_before_2.4_slides`.

Checked 26 December with a pretend microphone, not a real one. Use `bpdr_sts/Show-Panel.ps1` (app on http://127.0.0.1:8525 and slides). The older `Demo_Script_January_2027.md` is for another app (8505), which was not checked.

## The day before
- [ ] Do one full practice with the real laptop, microphone, speakers and room.
- [ ] Hum the exact tune you will use, three times. Keep the best one as a WAV file on the desktop.
- [ ] Copy `Component1_Panel_Slides.html` and the PDF to a USB stick. The PDF has no sound.

- [ ] **Do not remove, update or clean Codex before the demo.** The app's Python is inside its cache folder (`C:\Users\lnipu\.cache\codex-runtimes`). If that folder goes, the app cannot start. The slides still work. **Backup, tested 26 December:** if the app does not start, run `Start-Demo-From-Backup.ps1` in the same folder. It uses a copy of Python in `C:\Users\lnipu\J26_demo_python_backup` (do not delete it).

## 30 minutes before
- [ ] Plug in the charger. Close WhatsApp, video tools, Antigravity and Claude Code.
- [ ] Right-click `bpdr_sts/Show-Panel.ps1`, Run with PowerShell. The app took 16 seconds to start. Do not close the small black window.
- [ ] Open **Try it**. Allow the microphone. Make one recording.
- [ ] Turn off notifications and set the speaker volume.

## During the demo
1. Slide 3: play before and after for person 2.
2. App, **Try it**: press **Start recording**, hum for about 10 seconds without long silences, press **Stop**. The answer took 7 seconds.
3. The "after" sound starts by itself. Then play "before".
4. If the chords do not fit, press **Version 2** or **Version 3**.

## If something goes wrong
| Problem | Do this |
|---|---|
| It says you were speaking | Press **No, I was humming or singing**. Took 11 seconds. Say: "It told us it may be wrong, and I can correct it." |
| "We heard almost nothing" | Move closer and record again, at least 3 seconds. |
| The microphone fails | **Choose File**, take the WAV from the desktop, **Use this file**. |
| The app stops | Run `Show-Panel.ps1` again, or play the sounds on slide 3. They need no app and no internet. |

## Better not to do
- Do not sing with words unless you practised it: 1 of 5 test singers was taken for talking. All 9 normal test hums were heard correctly.
- Do not open the tab **What is left**: it shows our private to-do list.
- Do not say the Safe Notes method is proven. It is on another page (8526) and still needs its final test.
