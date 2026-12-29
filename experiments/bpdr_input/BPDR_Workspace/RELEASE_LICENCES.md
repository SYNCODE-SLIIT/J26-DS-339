# What may be released to the public? (27 December 2026)

This is our own reading, not legal advice. "Free app" = given away, not sold.

| Part in the app | Learned from / made by | Licence | Free app | Sold app | What to do |
|---|---|---|---|---|---|
| Note finder (Component 1) | HumTrans; Vocadito | HumTrans CC BY-NC 4.0; Vocadito CC BY 4.0 (checked on Zenodo, 27 December) | Probably, with credit | No | For a paid app: retrain on other data |
| Note chooser for humming (Component 1 2.3) | HumTrans | CC BY-NC 4.0 | Probably, with credit | No | For a paid app: retrain on other data |
| Talking / humming / singing check | NUS-48E; HumTrans | NUS-48E research use only | **Not clear, treat as no** | No | Tried on open data 27 December: did not pass (sung clips called talking 7.6%, allowed 6). Still open |
| Finder of unclear parts (Tune Helper) | NUS-48E | Research use only | **Not clear, treat as no** | No | Tried on open data 27 December: did not pass (spoken parts found 67%, needed 75). Still open |
| Syllable finder (Tune Helper) | LibriSpeech and its alignments | CC BY 4.0 | Yes, with credit | Yes, with credit | Done on 27 December: replaced the one learned from NUS-48E |
| Suggested tunes model | POP909; Nottingham | MIT; GPL-3 | Check the GPL data and the song rights | Check | Safer: train on POP909 alone. The songs themselves belong to others |
| Pitch line (Parselmouth / Praat) | others' program | GPL-3 | Yes, if our app code is also shared under GPL-3 | Only under GPL-3 | Or replace it by an open tracker and test again |
| SwiftF0 0.3.0, second pitch line for noisy rooms (tested 28 December, did not pass) | others' program and model | MIT | Yes, with the licence text | Yes, with the licence text | Not in the app: switched off, not opened |
| WORLD (pyworld) | others' program | Modified BSD / MIT, check | Yes, with credit | Yes, with credit | |
| Sung imitation set (Zenodo 5001716) | used to design and test 2.4, no model learned from it | CC0 | Yes | Yes | |
| Basic Pitch | Spotify | Apache-2.0 | Only used for a test, not in the app | | |
| Whisper | OpenAI | MIT | Only used for a test, not in the app | | |

**So today the app can be shown as a research demo. It should not be put online for the public yet.** Also needed first: consent and deletion rules for people's recordings, and ethics approval for any study.

Checked on 27 December: the only trained files the two apps open are `note_finders.npz`, `voice_kind.json`, `find.json`, `syllables.npz` and `ideas.npz` (the last one is switched off).

When the two NUS-48E parts are replaced: talking from one data set and singing from another can teach the model the microphone and not the voice. Keep the NUS pairs (same person reads and sings) only as a test.
