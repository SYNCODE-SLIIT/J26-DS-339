# Plan: Component 1 that knows how much of a tune is in a voice

**Approved by the owner, 22 December 2026.**


## The Teacher (new main idea, chosen by the owner on 23 December 2026)

**In one sentence:** the app listens to more than one try, learns how this person usually goes wrong, works out the tune they *meant*, and asks them to repeat only the part it is unsure about.

**Why it matters:** the next components need the tune the person meant. A beginner sings it wrong, and one try does not hold enough information. A real teacher asks to hear it again. The Hum Reader below stays: it is the teacher's ear.

### Decisions (owner, 23 December 2026)
| Decision | Choice |
|---|---|
| Main idea | Teacher with several tries. Not a voice beautifier (already done: NSVB 2022, ConTuner 2024, SRF-SVB) |
| Final sound | The person's own voice, fixed, with a band; before and after buttons |
| Asking | Result after the first try, then "sing this part once more" only where unsure |
| Official test | Run once now, **note finding only**. Key, beat, chords and second tries of the test files stay unopened |

### What we measured before proposing it (`tools/pilot_takes.py`, no training)
- The official training part has 6,038 tunes hummed twice by the same person; we already have 535.
- 291 usable pairs, 7,369 notes: 11.2% of notes are wrong in the first try; **68% of those are right in the second**. 32% are wrong again, which plain averaging cannot remove. "Wrong" here is as measured by our program; it can include pitch reading errors, so 20 examples must be checked by ear before we say this in public.
- Right notes, one try against the plain average of two: real 93.4 to 95.1, +1.7 [1.2, 2.3]; simulated bad 51.2 to 59.6, +8.5 [6.7, 10.3].
- The bad result is too kind: simulated mistakes do not repeat, real ones partly do.
- Real humming, where the two tries agree 96.4% of notes are right, where they do not 87.2%.
- The key is not better with two tries (52 pairs, 78.8 and 76.9).
- **Against us:** on simulated bad humming, notes where the tries agree are not more often right (62.0%) than where they do not (64.2%). So disagreement alone cannot tell the app what to ask there.

**Two checks before any training (`tools/check_habits.py`):**

| A note was wrong in one try. In another recording of the same tune | Same person (582 pairs) | Another person (4,182 pairs) |
|---|---|---|
| wrong again | **33.4% [30.0, 36.7]** | 20.2% [18.4, 21.9] |
| wrong again in the same way | **23.4%** | 8.8% |

So part of the mistakes is personal, not only a hard note. This does not yet show that the same person makes the same kind of mistake in *other* tunes; that is tested in T2.

| Right notes, % | One try | Average | Joint reading of both | Most possible (right in either try) |
|---|---|---|---|---|
| Real, 291 pairs | 93.5 | 95.2 | 94.2 | 98.3 |
| Simulated bad | 51.2 | 59.5 | 56.0 | 76.0 |

There is room above the average: about 3 points on real, 16 on bad. The average is the strongest simple method, so it is the one to beat.

### T0 done: official test of note finding (23 December, one run, rules locked first)
`bpdr_sts/declarations/hum_reader_official_notes_test.json`, result `bpdr_sts/results/reader/official_notes/test_result.json`. Songs never heard.

| Official test, F1 | Recordings | Our model | Rules (old app) | Published |
|---|---|---|---|---|
| **Main: published labels, any octave** | 440 | **72.7 [69.0, 76.2]** | 64.7 | 67.3 |
| Same, exact octave | 440 | 39.4 | 35.7 | **65.1** |
| Never heard singers (M03-M05), any octave | 94 | 71.0 [63.8, 77.7] | 60.0 | - |
| Labels that follow the score, any octave | 300 | 87.9 [85.9, 90.1] | 78.3 | - |
| M03 alone / M02 alone | 6 / 48 | 14.7 / 49.6 | 11.9 / 46.7 | - |
| All files with the original labels | 769 | 3.7 | 5.5 | - |

**Success by the rule: the whole interval is above 67.3.** Say with it: (1) the paper does not state its files; 440 is our reading of its text and code. Its README says all 769 files gave a similar score, which does not fit our 3.7 on the original labels, so something about their setup is still unknown. Check to do: score the published result files of VOCANO, MIR-ST500 and JDC-STP with our program; 56.4, 60.4 and 49.0 would prove the setup is the same; (2) compared with their printed number, not run by us; (3) exact octave is far lower than theirs; (4) with the original labels both our methods are near zero, and ours is lower than the rules: the paper also says these times are wrong, but nobody should use them to judge us or others; (5) M02 and M03 are weak and need a look, without changing anything because of it. This test set may not be used to choose anything from now on. **Key, beat, chords and pairs of tries of the test files are still unopened.**

### What is new, and what is not
| Known work | What it does | What is missing |
|---|---|---|
| Guillory, Basu, Morris, AAAI 2010 | learns one singer's pitch habits from a training session with known tunes | needs known tunes; one try |
| Little, Raffensperger, Pardo 2007-08 | tunes a hum search to a user from feedback | finds known songs; does not join tries |
| VocaRefiner, SMC 2013 | person mixes several recordings by hand | does not work out the meant tune |
| McVicar et al., ICASSP 2014 | votes across repeated choruses for the words | words, not wrong notes |
| Singing mistake finders, 2026 | compare with a teacher's recording | need the right answer first |

**Our claim, to be tested:** without knowing the tune, a model can separate *slips* (change between tries) from *habits* (repeat), and so recover the meant tune better than one try, the best try, or the average. And asking again only for the unsure part gives more than repeating a random part of the same length. Not found in our search on 23 December (search only, some papers seen only in short form), so never say "first in the world".

### Novelty rule (owner, 23 December 2026)
**We may not use or join other people's work and call that new.** So every part is put in one of two lists, also on the slides:

| Ours, must be shown by our own tests | Tools by others, always named, never claimed |
|---|---|
| **The question:** find the tune a person meant from their own imperfect tries, when nobody knows the right tune | Transformer, GRU, PyTorch |
| **The method:** separate slips from habits, by learning from pairs of tries of the same person: what one try can and cannot tell about the other | pitch tracker, PSOLA voice change, key profiles |
| **The asking rule:** choose the one phrase to repeat by how much it is expected to help | HumTrans recordings and labels, POP909, Nottingham |
| **The findings:** 68% of wrong notes are right in the next try; about a third of the published labels do not follow the score | the band sounds, before and after player |

The novelty **fails** if our model is not better than the plain average of the tries (anybody can average). Then we say so and do not call it new. The good sound (phase T4) is for users; it is not the research. Before the paper: read the closest papers in full (Guillory 2010, VocaRefiner 2013, McVicar 2014) and search again.

### The model
- **Input:** the notes of 1 to 3 tries from the Hum Reader, lined up with each other (pitch steps and lengths).
- **Habit part:** a small set of numbers for the person: how much they squeeze big steps, drift up or down, spread, slide into notes. Learned from the person's tries of this and other tunes, never from a known tune. A mistake that is the same in both tries looks like the meant note; only what we know about the person and about music can find it.
- **Tune part:** a small Transformer over the lined-up notes. For each note: a chance for every semitone. The chance is the honest confidence.
- **Asking part:** picks the phrase where one more try is expected to help most.
- **Why small:** few thousand real pairs and no graphics card. Any number of tries works, so one try still gives a result.

### Change by the owner, evening of 23 December 2026
"If it is not innovative or does not solve our problem, we do not need it. Improve the model to give the user a good output. Take the most suitable way." So: **the sound after one try comes first (T4), and the Teacher gets one small test on the 291 pairs we already have, no new download.** Rule, written before that test: go on with the Teacher only if the small model beats the plain average on **real** pairs, person and song new, with the interval above zero. If not, the Teacher stops, and "sing it once more" may still use the plain average.

**Result of the small Teacher test (23 December, 104 tries, 47 songs, 5 people, person and song new):**

| Right notes, % | Plain average | Network sees both tries | Network sees only their average |
|---|---|---|---|
| Real | 95.0 | 95.9, +1.0 [0.4, 1.6] | 95.8 |
| Simulated bad | 59.0 | 62.7, +3.7 [2.1, 5.0] | 62.8 |

The written rule passes, **but the claim fails**: seeing the tries separately adds 0.1 [-0.0, 0.3] on real and -0.2 [-0.7, 0.4] on bad. So "separating slips from habits" is not shown and **we do not claim it. The Teacher stops as the research idea.** The gain comes from a trained reader that uses the musical context.

**Next small test, rule written before: the trained reader after ONE try.** It goes into the app only if, person and song new, (a) it finds more meant notes than today's reading on real hums with the interval above zero, and (b) it makes fewer than 2% of the right notes wrong.

**Result of the one-try reader (23 December, 316 tries, 192 songs, 6 people, person and song new):**

| Right notes, % | Today's rules | Trained reader | Gain | Right notes made wrong |
|---|---|---|---|---|
| Real hums | 92.1 | 92.9 | +0.8 [0.4, 1.3] | 1.0% |
| Simulated bad hums | 50.2 | 54.4 | +4.2 [3.4, 5.1] | 9.7% |

**CORRECTION, same evening: the reader is OUT of the app.** "Today's rules" above were not told the key, but the app's reading is told the Key Judge's key, so that was the wrong comparison. The reader also ignored the key the chords use, so voice and band could clash. Checked again on dev songs (`tools/check_agree.py`, 30 real and 30 bad hums, best key):

| | Notes right, app | Notes right, reader | Reader's notes in the chosen key | Reader fitted to the key, against the app |
|---|---|---|---|---|
| Real | 95.2 | 94.2 | 96.0% (app 100%) | +0.3 [-1.1, 1.8] |
| Bad | 56.9 | 52.7 | 70.1% (app 100%) | -0.3 [-2.9, 2.4] |

No gain is shown, so it stays off (`models/hum_reader/off/notes.pt`, not connected). Chord notes on strong beats in the app's reading: 75.4% real, 74.4% bad.

Limits of the first table: the 2% rule was not written for bad hums, and there 9.7% is far above it; one person of six got worse (F02, 88.7 to 86.4, 22 tries or fewer); bad hums are simulated; almost half of their notes are still wrong. The app model itself was trained on all six people, so these numbers are for the method, not for that exact file. This is a small gain, not a new research idea.

**Studio voice (T4), first version in the app:** `src/bpdr_sts/studio_voice.py`, examples in `results/studio_voice/`. Sung time within 20 cents of the chosen note on five examples: 14-59% before, 81-99% after (goal 95%: met on 2 of 5; "before" also counts a whole hum that sits between piano notes as out of tune). This shows the voice reaches the notes we chose, not that we chose the notes the person meant. Not checked yet: whether people like the sound, and whether words stay clear.

### Search for a new idea for bad humming (23 December, late)

**Rule written before the last pilot run:** letting one fix by ear change our belief about the other notes ("quiet") is kept only if it beats a simple note editor after 6 fixes, middle listener, with the interval above zero. One rerun after correcting the way the tune is read out; no more versions.

**Results (simulated mistakes AND simulated listener, 26 dev hums used before, about 24 notes each; not evidence about people). Files: `results/reader/listen/`, `tools/pilot_listen.py`, `pilot_ear.py`, `pilot_ear_fair.py`, `pilot_ear_same.py`.**

| Way | Right notes: start | after 6 | after 10 |
|---|---|---|---|
| Choose between two short versions (our choice of question) | 46.6 | 51.1 | 54.4 |
| Simple note editor, person fixes by ear | 47.6 | 65.4 | 77.2 |
| Our "one fix updates the others" | 47.6 | 64.6 | 75.9 |

Middle listener. Our method minus the editor after 6 fixes: -0.9 [-1.9, 0.0]. **The rule fails: dropped.** A first comparison looked like +26, but only because the editor's listener was given less information. The rise 48 to 77 comes from the listener accuracy we assumed.

**Closest work, read:**
- Shiraishi et al., IPSJ 2026 (2 pages, Japanese): humming tool for beginners; shows 5 possible keys with one corrected tune each, marks unsure notes, drag a note and hear it. So our "Version 1/2/3" and by-ear editing are **not new**. It reports no user test; that is its future work.
- Hutchins and Peretz 2012: non-musicians matched single notes with a slider with 3% errors, about 24 s a note; singing the note again did not help. Single notes given to them, not whole tunes from memory.
- Halpern and Pfordresher 2021 (risk): less accurate singers were also worse at finding a song's exact first note on a keyboard.
- Zhou 2020: choosing between made-up tunes; no humming. ComposeOn 2025: humming, no note correction described, no accuracy against the meant tune. arXiv 2610.11524 (2026): automatic correction; does not check what the singer meant.

**Proposed question (needs the owner's yes and ethics approval):** can people who hum a tune badly recover it by ear, and is that better than humming again for the same time? Not found in our search; say it that way. It is a finding about people, not a new algorithm. Can fail: the tune in their head may also be wrong, or fixing by ear may be too slow.
Not checked: MIR-QBSH (4,431 real hums of 48 known songs) - its page did not open and we do not know the licence.

### BPDR first: can the proposed method still help? (owner, 23 December, late)

Owner: "BPDR is our novelty, we proposed it. Check it first, then see if we can improve it."

**Record so far:** three fair tests, no gain from the two BPDR losses over simpler training (R2 fair control 18 Nov, note-centre model, note-boundary model). All of them used data with trusted answers, where the ordinary loss already teaches the same thing (proposal 3.7). **New idea to test: use the two BPDR rules on hums whose right tune is NOT known.** There "same sound, other boundaries: same repair" and "note moved by e: repair moves by -e" still hold.

**Two gates, written before running:**
1. *Room:* the app's reading (Hum Reader notes, Key Judge, rules) on dev hums. Go only if wrong boundaries (mean of split, merge, shift) cost at least 5 points of sung time with the right meant note, on real or on bad hums.
2. *Labels are the limit:* the same small network with 5%, 20% and 100% of the labels, person and song new. Go only if 100% beats 5% by at least 3 points on bad hums.
If a gate fails: stop, and do not look for another place for the losses.

**Owner's objection, same evening:** "We corrupt the input ourselves and check whether the model undoes it. That is not a good method." Checked on 42,637 hummed notes with a written tune (`tools/bpdr_real_mistakes.py`): real mistakes are 16 cents typically, 12% of notes are more than 50 cents off and they come in groups (after a wrong note 25% of the next are wrong too); ours are 51 cents, 50%, with no groups. The objection is right.

**Test, rule written before running (`tools/bpdr_natural.py`):** same network, same real hums, person and song new; only the added mistakes in training differ: (A) made by computer as before, (B) none added, (C) real mistakes copied from other training people. Judged on REAL hums only: notes really wrong that get fixed, and right notes that get broken. C is better than A only if its share of right sung time is higher with the interval above zero. If not, how the mistakes are made is not what limits us.

**BPDR with real pairs - rule written before running (`tools/bpdr_pairs.py`).** The proposal says: if the pitch moves by e and the meant note stays, the repair moves by -e. Until now we made e by computer. Two real hums of the same tune give a REAL e: they differ, the meant tune is the same, so repair 1 minus repair 2 = -(pitch 1 minus pitch 2). No written tune is needed, only that it is the same tune. We have 2,382 such pairs (291 same person). Pairs are lined up from the sound only.
Same network, 20% of the training hums with written tune, the other 80% without. Person and song new, tested on real hums, no computer-made pitch mistakes in training except in arm 3:
1. labels only; 2. labels + the model's own guesses on the rest; 3. labels + BPDR as proposed (computer-made e) on the rest; 4. labels + BPDR with real pairs on the rest; 5. all labels (the ceiling).
**Go only if** gate 2 passes, and arm 4 beats arms 1, 2 and 3 with the interval above zero, and in at least 3 of the 4 people. One run, no variants. This is about needing fewer labels, not a claim about the app.

**Results, 23 December (one run each; `results/reader/bpdr_free/`):**

- **Gate 1 passes, with a warning** (30 hums): wrong edges made by computer cost 15.6 [12.5, 18.6] on real and 7.4 [4.1, 10.6] on bad hums, mostly joined notes. But perfect edges would gain only 0.1 [-4.4, 3.8] on real hums, so in normal humming our note finder leaves BPDR's boundary part almost nothing to fix. The small network that works on time steps hardly changed with wrong edges.
- **Gate 2 FAILS** (231 hums, 4 people): 100% of the labels against 5%: bad hums -0.3 [-0.5, -0.1], real hums +1.7 [1.2, 2.2]; 3 on bad hums were needed. By the rule we stop. Note: this gate used computer-made mistakes, which the owner objected to.
- **Owner's objection confirmed in training** (231 real hums, 192 or fewer songs, 4 people, person and song new), right sung time: computer-made mistakes 82.9, mistakes copied from real people 84.3, **no added mistakes 86.4** (+3.5 [2.8, 4.2] over computer-made; best in 4 of 4 people). Really wrong notes fixed: 34% against 47%. On computer-made bad hums no added mistakes was not better (-0.7 [-1.3, 0.0]). Limits: good singers, one run, training and test hums are the same kind, and this network is not better than the app.
- Copying real mistakes is not new (BERT-APC 2025 does it). Two real hums of one tune in place of a made mistake: not found in our search.
- `tools/bpdr_pairs.py` is written but **NOT run**: gate 2 failed. Needs the owner's yes.

**Owner, 23 December, late: yes, run both. BPDR is the main novelty and we may change the method; making mistakes by computer is not needed.** Changes made BEFORE the run, after seeing gate 2:
- Check 2b: the label check again with no computer-made pitch mistakes and right edges; judged on real hums; passes if 100% of the labels beats 5% by at least 3 points (same bar as before).
- Real-pairs test: runs whatever 2b says, because the owner asked for it. Written tunes for only 5% of the training tunes (was 20%): gate 2 showed that 20% is already as good as 100%, so there would be no room. No wrong edges in training, except in arm 3 (BPDR as first proposed). All 6 people, 3 runs each, the 3 runs averaged.
- Go only if real pairs beats labels only, own guesses and made_e, each with the interval above zero, and in at least 4 of 6 people. One run, no variants.

**Results of the repeated check and the real-pairs run (23 December; 295 real hums, 174 songs, 6 people, person and song new; `labels_real.json`, `pairs.json`):**

- Check 2b FAILS its bar: 84.9% right with 5% of the labels, 86.6 with 20%, 86.7 with all; +1.8 [1.3, 2.2], 3 were needed.
- Real-pairs BPDR FAILS. Average of 3 runs: just rounding 82.0, old BPDR (made_e) 79.5, **real pairs 84.6**, labels only 85.2, own guesses 86.0, all labels 87.0. Real pairs minus labels only -0.6 [-1.2, 0.0], minus own guesses -1.4 [-2.0, -0.8], minus old BPDR **+5.2 [4.3, 6.1], better in 6 of 6 people**.
- **Correction:** arm made_e is NOT BPDR exactly as proposed. The proposal moves pitch by 10, 20 or 30 cents; here the made mistakes were typically 29 cents, 34% above 50 cents and some a whole note, plus wrong edges. So the +5.2 and the 5.7 loss against labels only speak about LARGE made mistakes. The same limit holds for 82.9 against 86.4. For BPDR close to the proposal use the 18 November control: no advantage (18.997 against 18.747 cents). F02 has only 11 test hums.
- Why (`tools/bpdr_pairs_why.py`, 3 people, run 0): on new songs the two hums got the same note no more often after pair training (82.7 to 82.0, 79.9 to 79.7, 71.4 to 72.4). So it did not carry over to new songs. Not known: whether the loss was too weak or the pairs hold too little. The weight was fixed beforehand and not tuned.
- By the rule: stop, no variants on these hums. Even all labels gain only 1.8, so on good hums there is almost nothing left to learn. Real bad hums with known tunes are what is missing.
- Known relatives to name in any paper: Noise2Noise (learning from two imperfect copies), and arXiv 1805.02603 (two performances of one song, one good and one out of tune; its pairs were made by computer and it needs the good one as the answer).

**Computer:** Core Ultra 5 125H, Intel Arc graphics, NPU (AI Boost). PyTorch here is the CPU version. No PyTorch training support for the NPU was found; the Arc chip can train with the "xpu" version of PyTorch (separate install, owner's yes needed).

**Panel material (owner asked, 23 December):** slides `bpdr_sts/Component1_Panel_Slides.html` (PDF backup), paper draft `bpdr_sts/Component1_Paper_Draft.pdf`, both built from the saved results by `bpdr_sts/tools/build_panel.py`; start with `bpdr_sts/Show-Panel.ps1`; talk in `documentation/Panel_Talk_January_2027.md`. Told honestly: BPDR has no proven advantage. The lead of "no mistakes added" was not the planned comparison and needs a second test.

### Interview with the owner, 23 December 2026 (evening)
| Decision | Answer | By |
|---|---|---|
| Main message | The purpose of Component 1 comes first. BPDR leads if it succeeds; if not, another method must do the job. So BPDR is compared with other ways on the same real hums | owner |
| Ethics | **Not approved** (first answer "already approved" was corrected by the owner). Order: a good model first, then the form. No recordings of other people until then | owner |
| Data for bad humming | A public dataset, plus trials on the owner's own voice | owner |
| When to leave BPDR | One final fair test on real bad hums, rule written first. If it loses, the best other way becomes the main method and BPDR is reported honestly | owner |
| The right answer | Known songs, and later fixing by ear | owner |
| Sound of "after" | Owner has not listened yet, so the sound stays as it is | owner |
| Where to publish | Thesis first, then a workshop paper | owner |

| Download | Tararira QBH only (CC BY 4.0, DOI 10.5281/zenodo.24750005) | owner |
| Split | 4 singers to build (03, 04, 07, 08: 55 recordings), 6 closed (01, 02, 05, 06, 09, 10: 51 recordings). Drawn by a fixed random rule before any audio was opened: `datasets/tararira_qbh/split.json` | owner; draw by Claude |
| Win rule | Clearly more right notes than today's app on the 6 closed singers (interval above zero), and fewer than 2 in 100 right notes made wrong | owner |
| Demo app | Frozen from 23 December until after 31 December. New work stays separate | owner |

**Methods in the race (decided by Claude, list may change only before the closed singers are opened):** (0) today's app; (1) plain rounding in the key; (2) BPDR Transformer with real pairs; (3) a Transformer that has learned from many tunes which notes usually follow each other, joined with what was sung; (4) BPDR together with 3. Method 3 is close to known work (BERT-APC, RF-SPC), so winning with it makes a better app, not a new method. BPDR is only the reason if 4 beats 3.

**Steps:** a) score program and today's app on the 4 build singers, and check if 6 closed singers can show a real difference at all (by 2 January); b) build 2 to 4 (by 20 January); c) freeze, write the declaration, open the closed singers once (by 31 January); d) winner into the app, then the ethics form with these results (February); e) thesis (April), then a workshop paper.

**Known limits:** 6 singers are few, so the answer may be "not clear"; sound is telephone quality (8 kHz); people sang any part of the song from memory, so recordings must be lined up with the tune by program, checked on build singers only; the 12 songs are the same in both groups, so none of these tunes may be used in training; the untrained singers may also sing quite well, which step a) must check. The songs are by The Beatles: do not put the recordings or tunes in slides or the app.

**Put off:** recording other people and the listening test (ethics comes after the model); the exact octave weakness; the "no mistakes added" repeat (it runs inside step b). The owner's own voice is a trial of the app, not evidence.

**Step a) done, 23 December: today's app on the 4 build singers** (`tools/race_strict.py`, `race_report.py`, `race_ruler.py`; `results/race/`). Closed singers not opened.
- **The ruler.** The first version bent any tune to the voice (wrong song 46, right song 51) and was thrown away; do not quote its numbers. The strict one follows the song's rhythm: right song first of 8 in 54 of 55. On 36 hums with known notes it recovers 92.5% of the notes (87.5% when made worse), and measures "more than 50 cents off" as 39.8% where 40.4% is true. Wrong songs still score 41.5% for the app, so about 40 is near the floor, not 0. Score = share of sung time with the right note; no note counts as wrong.
- **49 of 55 recordings have a sure tune. Today's app: 51.4%.** Singers 46.1, 54.0, 56.4, 47.6. One recording refused. Plain rounding 47.2.
- **Where it goes wrong:** no note during 19.4% of the sung time; only 65.4% of note starts found within 0.15 s. Rounding every step without any notes gives 62.7; rounding with the right note edges gives 73.7 (a best case, because those edges come from the ruler). So edges cost up to about 22 points; the rest is mostly pitch.
- **These singers really are less exact:** 27.2% of notes more than 50 cents off, against 11.7% in HumTrans.
- **What 6 singers can show:** the edge gain differs much between singers (13 to 39), so a gain of that kind must be about 14 to 18 points; a gain as even as app over plain, about 5. A "not clear" result is likely for small gains.
- **For BPDR:** Rule 1 (same sound, wrong edges, same repair) had nothing to do in humming (gate 1: 0.1). In singing with words there is real edge trouble, so this is the fair place to test it. That is a reason to test, not a result.

**Correction to step a), 23 December, late (found in an independent review, before any training):** "edges cost up to 22 points" does not hold. Right edges also score 68.3 against wrong songs (app 41.5), so over the wrong-song level the app has 9.9, every step 11.0, right edges only 5.4. Do not use the 22 as a reason for BPDR.
**Words or telephone sound?** (`tools/race_band.py`, Vocadito singing, 40 clips, human note starts within 0.15 s): today's finder 63.0% with full sound, 59.3% with telephone sound; silent during 25% of the singing in both. So the words are the cause. The old rules find 78% (89% of their notes right, finder 96%).

**The three methods, rules written before building (replaces the list of five):**
- **A. Finder for singing:** today's finder trained further on HumTrans plus Vocadito singers outside the 15 held-out ones, sometimes without the bands above 4 kHz. Checked on the held-out Vocadito singers (seen before, so only a development check). Goes on if F1 of starts there beats both today's finder and the old rules, interval above zero.
- **B. BPDR Transformer, Rule 1:** two REAL readings of the same sound (finder edges and rules edges) must give the same meant note. No made-up mistakes. Written tunes from HumTrans only.
- **C. The same Transformer without that rule, two forms:** C1 the same two readings as extra training (augmentation-only); C2 no edges at all (frame-only).
- No Tararira recording is used for training, also not the build singers, because the closed singers sing the same 12 songs. MIR-1K stays closed.
- **Scores, always apart:** starts found and right; time without a note; of the notes sung more than 50 cents off, how many are fixed; of the time today's app has right, how much is broken; score on the right song minus score on wrong songs.
- **BPDR wins only if** B beats both C1 and C2 (right song minus wrong song, 3 runs averaged) in at least 3 of 4 singers, and breaks fewer than 2 in 100. If not, no variants; the best other method goes on.

**Result of the three methods, 23 December, late** (`tools/race_finder.py`, `race_transformer.py`, `race_compare.py`; `results/race/compare.json`; 49 recordings, 4 build singers, 3 runs each; lift = right song minus wrong songs):

| Method | Right | Lift | Silent | Off notes fixed | Today's right time broken |
|---|---|---|---|---|---|
| Today's app | 51.0 | 9.6 | 19.9 | 33.1 | 0 |
| Old rules in the app | 66.4 | 14.0 | 1.9 | 36.6 | 17.7 |
| **A. Finder for singing, in the app** | **69.7** | **15.7** | 3.6 | 41.5 | 12.0 |
| Every step rounded | 63.3 | 11.2 | 0 | 9.5 | 27.5 |
| B. BPDR Rule 1 | 61.6 | 12.6 | 0 | 11.2 | 28.1 |
| C1. Same, both readings, no rule | 62.1 | 13.0 | 0 | 11.8 | 27.3 |
| C2. Same, no edges | 61.9 | 12.6 | 0 | 12.5 | 27.9 |

- **BPDR fails its rule:** it does not beat C1 or C2. Rule 1 on real edges adds nothing. By the rule, no variants.
- **A passes its own rule** on 15 held-out Vocadito singers: F1 of starts 80.0 against 73.6 (today, +6.7 [3.7, 10.5]) and 73.3 (old rules, +6.8 [3.8, 9.5]), 13 of 15 singers each. On the build singers its lift is higher than today's app for 4 of 4.
- **A does not meet the harm limit:** it breaks 12.0% of the time today's app has right; the owner's limit is 2%. So it is not yet the winner. Against the old rules its lift is only 1.7 higher (3 of 4 singers).

- **Humming is kept:** 51 hums, 35 development songs: right notes -0.5 [-0.9, -0.1], starts -0.2 [-0.6, 0.2] against today (`race_hum_check.py`).
- **Why A breaks notes** (`race_why_broken.py`, 144 readings): in 77 the Key Judge picks another key, and 17.1% breaks; with the same key 7.4%. So the key guess on singing is unstable, and even with a steady key the 2% limit is not met.
- **Next, proposed:** make the key guess steady on singing, then one frozen version of A goes to the closed singers. The 2% limit stays unless the owner changes it before they are opened. Weights: `results/race/finder_1..3.pt`; the demo app is not changed.

**Key guess for singing: rules written before running (23 December, late; `tools/race_key.py`).** Notes come from A, with the chances of its three runs averaged into one reading. Fixed list, no additions after seeing results: K0 today's way (Key Judge on that reading); K1 Key Judge chances averaged over four readings (three single runs and the old rules); K2 as K1, multiplied with how well the pitch line itself fits each key; K3 as K1, but notes are only rounded, not moved into the key, when the key is not sure (below 70%). Also the perfect key, only as a ceiling.
Chosen: the one with the highest lift among those that break less than K0; it must beat K0 in lift in at least 3 of 4 singers. If the perfect key itself breaks more than 2%, the 2% limit cannot be met by the key, and the owner decides before the closed singers are opened.

**Result of the key work (23 December, late; `results/race/key.json`, 49 recordings, 4 singers):**

| | Right | Lift | Broken |
|---|---|---|---|
| Today's app | 51.0 | 9.6 | 0 |
| K0 today's key way on the new finder | 69.6 | 15.7 | 12.0 |
| K1 four readings averaged | 69.5 | 15.5 | 11.7 |
| K2 with the pitch line | 70.8 | 16.6 | 12.7 |
| K3 only rounded when unsure | 65.5 | 14.5 | 22.0 |
| Perfect key (ceiling) | 74.4 | 20.5 | 9.9 |

- By the rule none is chosen: K1 breaks a little less but its lift is not higher; K2 has more lift but breaks more. **K0 stays.** The key way picks the right scale in only 39% of these recordings (the correct scale is our estimate from the written tune).
- **The 2% limit cannot be met or even measured this way** (`tools/race_harm_floor.py`): today's app against ITSELF, after cutting 30 ms and adding noise nobody hears, breaks 9.0% (over 2% in 27 of 48 recordings). Two runs of A against each other: 6.4%. So the limit fails every method, also no change at all. It also shows that today's app is unsteady on singing.
- **Open, owner decides before the closed singers are opened:** a new harm rule. Proposed: at least 3 notes gained for each one broken (about 4 on the build singers, so this was seen first), and lift above today's app with the interval above zero.

**Final test, accepted by the owner on 23 December (written before the closed singers are opened; `tools/race_final.py`, `declarations/race_final_2026-12-23.json`):**
- Main model: finder A, three runs averaged, today's key and beat way (K0). One run on singers 01, 02, 05, 06, 09, 10 (51 recordings).
- **Passes only if** (1) its lift is above today's app with the 95% interval over singers above zero, and (2) it gains at least 3 times the singing time it breaks. This replaces the 2% limit, which nothing can meet. The number 3 was chosen after seeing about 4 on the build singers.
- BPDR Rule 1 is in the same run. Changed before opening: instead of "3 of 4 singers and under 2% broken", it wins only if its lift is above both comparisons with both intervals above zero over 6 singers.
- The comparison with the old rules is reported next to the main result, whatever it says (build singers: +1.7 [-1.6, 5.0], not shown).
- If scoring crashes before the table prints: logged fix and a new declaration. After the table: nothing is run again.

**FINAL TEST RESULT, 23 December (run once, never repeat; `results/race/final/closed_result.json`, `closed_table.txt`): 6 closed singers, 51 recordings, 49 sure.**

| | Right | Wrong song | Lift | Silent | Gained | Broken | Ratio |
|---|---|---|---|---|---|---|---|
| Today's app | 56.3 | 48.7 | 7.6 | 23.5 | | | |
| **New model (finder A)** | **73.8** | 61.1 | **12.7** | 6.3 | 22.9 | 5.4 | **4.2** |
| Old rules | 73.1 | 61.4 | 11.7 | 2.5 | 23.7 | 6.9 | 3.4 |
| BPDR Rule 1 | 68.1 | 55.1 | 13.0 | 0 | 22.4 | 10.7 | 2.1 |
| Same, both readings, no rule | 68.3 | 55.4 | 12.9 | 0 | 22.4 | 10.4 | 2.2 |
| Same, no edges | 67.8 | 55.2 | 12.6 | 0 | 22.4 | 10.9 | 2.1 |

- **New model PASSES:** lift +5.1 [2.2, 8.0] over today's app, better for 6 of 6 singers; gains 4.2 times what it breaks.
- **Not shown to beat the old rules:** +1.0 [-0.7, 2.7]. Say this every time the result is shown.
- **BPDR Rule 1 FAILS:** +0.0 [-0.6, 0.7] and +0.4 [-0.5, 1.2] against the same model without it. The small Transformer itself has as much lift as the new model, but breaks twice as much.
- Limits: 6 singers; the same 12 songs as the build singers; telephone sound; singer 05 (4 recordings) scores below a wrong song with the three app methods; right notes come from our ruler, not from people listening. These singers are now used up.
- The shipped app is unchanged. The new finder may go in after 31 December.

### New research idea: four quick tests (24 December 2026)
Owner: "now we need to find new research idea for this component". Rules were set before each test. Build singers and HumTrans development hums only.

| Idea | Result | Verdict |
|---|---|---|
| 1. Each singer has their own pitch pattern (jumps too small, drift): learn it and undo it (`idea_pitch_map.py`) | Untrained singers 69.7 to 66.7, good hummers 86.1 to 78.6; with the answer known only 71.1 / 84.3. Neighbouring mistakes r = -0.12 to 0.16 | Out |
| 2. Chords that fit all likely keys and beats, not one guess (`idea_all_readings.py`) | 60.2 to 62.0, +1.8 [0.8, 2.9]; rule needed 2. The best of up to 16 readings would be 81.9 (cheat) | Just failed. Useful small part |
| 3. Play a few backings chosen by us, the ear picks (`idea_ear.py`) | Simulated ear that hears only chord fit: 57.4 with ours, 58.4 with the most likely, best guess 60.2 | Out in simulation. A real ear may use more than chord fit; needs people |
| 4. Same hum twice (`idea_same_twice.py`, `idea_same_twice_more.py`) | Copies that differ by 10 to 45 ms cut, noise at -60 dB, 1 dB loudness: another note 7.8% of time, **another chord 27.6%**, another scale 13% of copies, another speed 11.4%. 36 of 49 recordings change more than 10% of chords. Disagreement finds wrong moments only a little better than own confidence (AUC +0.014, rule .03) and voting does not raise lift (15.7) | The effect is large (rule a). Not a way to more accuracy (rules b, c failed). Vote of 4 lowers chord change only 29.2 to 23.3 |

Limits of 4: our app and our simple chord step only, 4 untrained singers, "cannot be heard" is assumed from the size of the changes, not tested with people. Not known if other systems do the same.

**Strict check of idea 4, rules written before running (24 December; `tools/idea_strict.py`).** One change at a time (cut 10 to 45 ms; noise at -60 dB; 1 dB quieter), an identical copy as control, recordings kept under 19.9 s. A "serious" chord change = the new chord shares fewer than two notes with the old one. The idea lives only if ALL hold:
1. cut or noise alone gives a serious chord change in at least 5% of the time, for untrained singers AND for good hummers;
2. the strong simple fix (finder and key chances averaged over 4 offsets, decoded once; two separate groups compared) leaves at least half of the serious change;
3. at least one public tool (librosa beat, librosa chroma key) changes its answer for at least 10% of copies with the same small changes.
If 2 fails it is an engineering fix for January. If 3 fails it is only our app.

**Result of the strict check (24 December):** serious chord change, % of time.

| | Untrained (55 rec., 4 people) | Good hummers (51 rec., 6 people) |
|---|---|---|
| Identical copy (control) | 0 | 0 |
| 10 to 45 ms cut from the start | **29.8** (any chord 38.4) | **5.5** (10.1) |
| Noise at -60 dB | 4.7 | 0.6 |
| 1 dB quieter | 0 | 0 |
| Cut, after the strong simple fix (4 offsets averaged) | 16.7 | 0.5 |
| librosa after a cut: other tempo / other key, % of copies | 31 / 24 | 15 / 18 |

- Rule 1 holds (hummers only just: 5.5, needed 5). Rule 2 holds for untrained singers only just (56% of the change is left, needed 50%); for good hummers the simple fix solves it. Rule 3 holds.
- Limits: 4 + 6 people; the two groups come from different datasets (telephone sound, words), so "weaker singer, less stable" is not shown; librosa's tempo comes in steps close to our 4% limit, so its tempo number may be too high (beats moved over 70 ms: 17% and 5%), and it was not made for a voice alone; the fix used only 4 offsets, more may repair more; nobody has checked by listening that the cut cannot be heard.
- **Status: the best candidate for the new research question. Waiting for the owner and the supervisor.** The 4-offset fix is also a cheap improvement for the app after 31 December, if it does not lower the lift (not tested).

### BPDR for stability (24 December; owner asked to use BPDR with the new idea)
BPDR was judged only on accuracy, and failed. Its Rule 1 is a stability rule, and stability was never measured. This is a NEW question for BPDR, chosen after its accuracy failure; every report must say so. **Test S1, rule written before running (`tools/bpdr_stable.py`):** the nine Transformers already trained (no new training), build singers and development hums, copies with 10 to 45 ms cut. BPDR passes only if the time with another note is at least 20% lower than in BOTH models without the rule, in both groups, interval over people above zero for the two groups together, and its lift is at most 0.5 lower.

**S1 result: FAILED.** Another note after a cut: BPDR 18.7% / 9.5% (untrained / hummers), both readings without the rule 17.5 / 9.1, no edges 18.4 / 9.5. BPDR minus them: +0.64 [0.36, 0.92] and +0.08 [-0.14, 0.28] points, so less steady, not more.

**S2, one test, rules written before running (`tools/bpdr_key.py`): the BPDR rule on the decision, not on the note.** Key Judge, continued from today's weights, person and song new. Five real readings of each training hum (three singing finders, the app's finder, the old rules). Arm R: right key + rule "two readings of one hum give the same chances for the key". Arm C: the same readings and steps, no rule. Two seeds. Tested on copies with 10 to 45 ms cut: 51 development hums (key known), 55 build recordings (steadiness only).
R passes only if (1) copies that change the key are at least 20% fewer than in C, over all 10 people, interval above zero; (2) right key on the hums at most 1 point lower than C; (3) it is steadier than today's Key Judge too. If it fails, BPDR is not used in the new idea and gets no further design.

**S2 result: FAILED (24 December).** Copies that change the key: with the BPDR rule 6.4%, same readings without the rule 6.1%, difference -0.4 [-1.4, 0.3] (wrong direction); today's Key Judge about the same (+0.1 [-0.7, 0.9]). Untrained 14.6 against 13.7, hummers 0.9 and 0.9. Right key on hums 81.2 in both. By the written rule: **no further BPDR design.** BPDR's place in the new study: a cure that was tested on notes (S1) and on the key (S2) and did not work, next to simple averaging, which does part of the job (29.8 to 16.7).

### New method: the Whole-Tune Judge (24 December; owner: leave BPDR, find a new method from the core job of Component 1)
Core job: voice to notes, key and beat that the other parts can use. Largest gap: chords 60.2 today, 76.6 with the true key and beat, 81.9 if the best of the app's own 16 readings were picked. Idea: make many COMPLETE readings of one hum (key x beat x notes) and train a judge that says which whole reading is the tune the person meant. It learns from the app's own real wrong readings, no made-up mistakes. Closest: Nishikimi et al. 2020 (joint generative model of keys, rhythm, notes; writes what was sung).
**Pilot, rule before running (`tools/judge_pilot.py`):** simple musical measures of each reading and a small learned judge; 288 development hums; tested person and songs never in the judge's training. Goes on only if it beats the best guess by at least 4 points, interval over songs above zero, and beats 'expected, one reading' (62.0). Reported next to it: the same judge without the whole-tune measures (only the chances of key and beat).

**Pilot result: FAILED (24 December).** 288 hums, 169 songs, 36 readings each. Best guess 60.2; expected 61.7; judge with chances only 61.0; whole-tune judge 61.9 (+1.7 [0.2, 3.4] over best guess, needed 4; +0.3 [-1.1, 1.7] over expected); simple line 57.2; best reading (cheat) 84.3. The cheat number is partly luck: the best of 36 is picked knowing the answer, so it is not a reachable target. Only tested: hand-made measures and a small judge, not a large trained one.

**Correction to the Whole-Tune Judge entry:** the pilot changed only key and beat. The notes were one fixed set from the OLDER note finder (`reader/beat/tunes.pkl`), not Finder A, so 60.2 / 61.7 / 84.3 belong to those notes.

### New method: learn from the band (24 December)
All ideas so far re-ordered the same information. New training signal: the REAL band that played while real, mostly untrained people sang (MIR-1K: voice and band on separate channels, 110 songs, 19 people, 133 minutes). A model hears only the voice and learns which notes the band played at each moment. No made-up mistakes, no hand labels. Known risks: karaoke singers hear the band, app users do not; MIR-1K may not be published before the author answers.
**Pilot rules, written before running (`tools/band_pilot.py`), singer and song both new (songs sharing one backing are kept together):**
B1. On MIR-1K the prediction is closer to the true band than the best simple way (smoothed sung notes; average profile of the guessed key; both mixed), interval over song groups above zero.
B2. On the 288 development hums, used as one more score over the same 36 readings, it beats 'expected' (61.7) by at least 2 points, interval over songs above zero. Its weight is chosen on other people.
Both hold: build it properly. Only B1: the signal is real but does not carry over to humming, say so. B1 fails: stop.
**Control for 'same hum' (`tools/idea_step.py`):** cuts of exactly 20 and 40 ms (whole analysis steps) against 10, 30 ms and between. If whole steps remove at least three quarters of the serious change, the cause is the analysis grid and it is an engineering fix, not research.

**Results (24 December).** B1 PASSED: 110 songs, 94 backings; closeness to the real band 28.8 against 24.0 for the best simple way, +4.8 [2.6, 7.2]; moved 7 s it falls to 23.6, so it does follow time. B2 FAILED: 61.9 against 61.7 expected, +0.2 [-1.2, 1.6].
**Control for 'same hum': whole analysis steps give 7.1% serious change against 30.7% for other cuts (untrained; 77% gone), hummers 1.8 against 4.0 (55% gone).** By the written rule, for untrained singers it is mostly our analysis grid (20 ms): an engineering fix after 31 December, not the main research idea.

**One follow-up on the right people, rule written before running (`tools/band_key.py`), chosen after B2 failed:** 4 untrained build singers, 49 recordings. The key is chosen from the Key Judge's chances times the fit of each key to the imagined band (fixed: 10 x correlation with the Krumhansl profile, no tuning). Passes if the lift is at least 1.5 above the Key Judge alone (15.7), at least 3 of 4 singers go up, and it also beats the same formula fed with the sung notes instead of the imagined band. Four people only: a pass is a reason to go on, not proof.

**Follow-up result (24 December): PASSED, first pass of a new method on untrained singers.** Lift 18.5 against 15.7 for the Key Judge alone (perfect key 20.5); right notes 72.5 against 69.6; right scale 51% against 39%; 4 of 4 singers up. Same formula with sung notes 14.7.
Checks (`tools/band_key_check.py`): all six training runs are above 15.7 (16.9 to 18.5; six averaged 17.3), weights 3, 5, 20 give 16.5, 18.3, 18.8; sung notes at any weight at most 15.5. BUT drawing the recordings again within the 4 singers gives +2.8 [-0.3, 6.2]; 16 recordings better, 9 worse, the rest the same. The honest expected gain is about +2, not +2.8.
**Status: WORKING NAME 'Imagined Band', chosen new method, promising, not proven.** Test was chosen after B2 failed. No gain on good hummers. No fresh untrained singers left (closed six are used up): confirmation needs new people (ethics) or another approved dataset. Prior work to separate from: Nakatsuka 2021 (voice and band matching score, 910,803 songs), COCOLA 2024, VocalKey (small key project, a cappella). Missing control: the same model trained on written melody + chords instead of real bands.

**Owner agreed on 24 December: 'Imagined Band' is the main method.**
**Control 1, rule written before running (`tools/band_written.py`): do real voices with real bands teach more than written songs?** Same model, steps and key formula, trained on POP909 melodies with their written chords: (a) 110 songs, exact melody; (b) 110 songs, melody with made-up pitch and timing mistakes; (c) all songs, same mistakes. Two runs each, against three runs on all MIR-1K songs. Same 4 build singers. Real bands count as needed only if their mean lift is at least 1.0 above the best written version and at least 3 of 4 singers agree. Otherwise written songs are enough: the method stays, the claim changes, and the MIR-1K licence stops being a problem.

**Control 1 result (24 December): PASSED.** Lift: Key Judge 15.7; real bands 17.7 (runs 18.5, 17.2, 17.3); written exact, 110 songs 16.2; written with made-up mistakes, 110 songs 15.7; the same with all 909 songs 15.2. Real minus best written +1.5 (needed 1.0), 4 of 4 singers. Use 17.7 (+2.0), not 18.5, as the number for the method.
Limits: the same 4 singers as before; the two sorts of training also differ in the songs and in the target (real sound against plain chord notes), so it is not yet shown that the singers' mistakes are the reason. **Control 2 to do: the same MIR-1K songs and bands, with the voice replaced by its corrected notes.** STS stays an app feature (owner asked 24 December).

**Control 2, rule written before running (`tools/band_corrected.py`): are the singers' own mistakes what teaches the model?** The same MIR-1K songs, bands, steps and seeds (5, 6, 7), but each sung moment is moved to the nearest note of the band's scale (glides and out-of-tune singing removed; fully wrong notes only partly removed, there is no written tune). If the mean lift falls by at least 1.0 below 17.7 in at least 3 of 4 singers, real mistakes matter. Otherwise we may not claim that; the gain then comes from real bands or songs.

**Key test on 19 more people, rule written before running (`tools/band_key_mir.py`).** MIR-1K singers, each heard only by the model that never saw them or their backing (runs 0 to 4, already trained). Pieces of 20 s. Right = same relative-major class as the real band over the whole song (an estimate from the band's sound, not a human label). Same fixed formula, weight 10. Passes if Judge + band is at least 5 points above BOTH the Key Judge and Judge + sung notes, interval over backings above zero. If the band loses here, no joint model is built around it. Limit: these singers heard the band.
**Control 2 has a fault, found before its result was read:** snapping to the BAND's scale puts the answer into the training input. Added arm: snap to the nearest semitone, no band used (seeds 5, 6, 7). Only this arm may support 'real mistakes teach the model'.

**What the next parts take in (read 24 December, nothing run or changed).** Vishwa: notes from audio; key, tempo and beats are still empty (`pipeline.py`). Pasan: notes + tonic + beat grid of exactly 16 bars, stops when a chord window has no melody. Rahul: Pasan's chords + key + genre, major only in the demo. In the demo, tonic, speed, metre and first beat are typed settings (default C, 120, 4, 0.0). Our older test: key one semitone wrong leaves only 2% of the chords unchanged, so the key is what they need most. `system.md` gives key and beat to melody understanding: we send estimates with confidence; Vishwa and the supervisor must agree.

**One voice model, design (nothing trained yet).** One shared listener (Finder A's conv + GRU, not a new Transformer: it beat ours in the final test) with outputs: notes, imagined band (12-way rolled pitch input, gives key), beat, kind of voice, confidence. STS = the speech route: writes a tune with known key, speed and beat, marked `generated`. BPDR = one on/off training rule in the joint model, one test only, off unless it wins. Pass rule for calling it one model: no output meaningfully worse than the separate models and at least one better; otherwise 'one system'. Built only if the 19-person key test passes.

**Papers read 24 December.** MIDIBack (arXiv 2609.28008): corrects off-key singing WITH the real backing track as input (81.5% to 35.8% without it), trained partly on MIR-1K, made-up detuning, no untrained test stated. SingSong (2301.12662): makes band sound from a voice, no key or note decision. BERT-APC (2511.20006, partly read): voice alone, music language model, detuning learned from real recordings. Narrow claim: predicted accompaniment as evidence for reading off-key singing when there is no accompaniment, with real against written controls.

**Key test on 19 more people: FAILED (24 December).** 308 pieces, 94 backings, right key class: Key Judge 45.5, Judge + sung notes 42.2, band alone 39.9, Judge + band 42.2. Band minus Key Judge -3.2 [-7.3, 0.7]; people better 4, same 5, worse 10. By the written rule **no joint model is built around the Imagined Band key.** The gain on the 4 build singers (+2.0) did not repeat on 19 people.
**Control 2, band-scale arm:** corrected singing 17.2 against 17.7 (runs 16.6, 17.2, 17.9): no fall of 1.0, although the answer leaks into it. 'Real mistakes teach the model' is NOT supported. What stands: the band's notes are predicted better than by simple ways (B1), without practical gain for the key.

**Control 2, fair arm (nearest semitone, no band used): 17.9 (17.4, 17.5, 18.9) against 17.7.** Singing with its out-of-tune part removed teaches just as well. 'Real mistakes teach the model' is rejected on these 4 singers. All band tests are finished; waiting for the owner: build the one shared model with BPDR and Imagined Band as on/off parts?

### ONE VOICE: the shared model (24 December, owner said yes after the failed 19-person test)
One listener (conv + GRU, 20 ms) feeds everything: notes, key, beat, kind of voice, and (switch) the band's notes. What the listener heard during each note is given to the key and beat parts, so they no longer see the notes only. Starts from our trained parts (finder_1..3 with the app's key and beat judges 0..2). `tools/one_voice.py`. New files only; the demo app is not touched.
**Four versions, 3 runs each, same steps and data order: plain | +BPDR | +band | +BPDR +band.**
BPDR switch: two real readings of one hum (other note edges) must give the same chances for the key. The plain version sees the same two readings without the rule. Band switch: MIR-1K singers, each note must tell which notes the band plays.
**Rules, written before running.** Compared run by run with the separate parts it starts from.
1. "One model" is allowed only if the plain version is not meaningfully worse: starts F1 on 15 held-out Vocadito singers and right notes on development hums at most 1.5 lower; right key and right beat on development hums at most 4 lower; lift on the 4 build singers at most 1.0 lower; kind of voice at most 2 lower; AND at least one of them better with an interval above zero.
2. BPDR stays only if, averaged over band off and on, lift rises by at least 1.0 and the key class of held-out MIR-1K singers does not fall by more than 1. Band stays by the same rule, averaged over BPDR off and on.
3. One look. No tuning after the result. Closed Tararira singers, VALID, M02 to M05 and the sealed tests stay closed.
Steps: 400 for every version (first set to 800, lowered for time before any score was seen; only a 6-step trial had been scored). Precision limits known before the run: right key is measured on 30 hums and right beat on 23, so one hum is 3 to 4 points.
MIR-1K: folds 0 and 1 (singers and backings) are kept for testing; speech pieces are used for testing only. Speech for training: NUS-48E.

**ONE VOICE result (24 December, 12 trainings, one look).**

| | Separate parts | Plain | +BPDR | +band | both |
|---|---|---|---|---|---|
| Note starts, 15 new singers | 80.0 | 80.1 | 79.3 | 79.8 | 80.0 |
| Right notes, humming | 72.8 | 72.4 | 72.3 | 72.4 | 71.8 |
| Right key, humming (30 hums) | 78.9 | 83.3 | 84.4 | 83.3 | 85.6 |
| Right beat, humming (23 hums) | 72.5 | 73.9 | 76.8 | 79.7 | 72.5 |
| Lift, untrained (4 people) | 15.7 | 15.0 | 15.3 | 15.2 | 14.4 |
| Key class, MIR-1K new singers | 43.6 | 40.7 | 41.0 | 43.6 | 41.9 |
| Kind of voice | 96.1 | 98.3 | 98.5 | 99.2 | 99.0 |

- **Rule 1: not passed, narrowly.** Nothing is worse than the allowed margins, but nothing is better with an interval above zero: key of hums +4.4 [0.0, 10.3] (3 hums), kind of voice +2.2 [-0.6, 5.1] (this interval was missing from the report and added afterwards, `tools/one_voice_rule1.py`). About equal to the separate parts; one of three runs was weak on untrained singers (12.4). It is not called an improvement and does not replace the separate parts.
- **Rule 2: BPDR off** (lift -0.2 [-1.2, 0.9], key class -0.7). **Band off** (lift -0.3 [-1.3, 0.6], key class +1.9 [-1.4, 5.6]).
- Reading: every way of using the same recordings ends near the same level. The only large gain in this project came from more real labelled voices (56 to 74). Untrained singers with known notes, key and beat are what is missing.

### LEARN FROM MORE REAL SINGING (24 December; owner: keep improving the model, ethics comes later)
Reason: only more real voices ever gave a large gain. Found on this computer: 1,604 full songs with voice under open licences (MTG-Jamendo), a voice separator that now runs at about real time on the graphics chip, and GAME (MIT licence), a ready voice-to-notes model.
**Test G, a public baseline that was missing, written before its scores were seen (`tools/game_compare.py`):** GAME's notes against Finder A on the 4 build singers (lift, right), 15 new Vocadito singers (note starts) and development hums (right notes), with the same key and beat judges. If GAME is better by an interval above zero on the singers and not worse than 1.5 on hums, it (or both together) becomes the note part of the component and is named openly as others' work. If not, Finder A stays, now shown against a public model.
**Test K (`tools/song_key.py`, after the separation):** key and beat judges trained further on separated voices, with the key and beat of the FULL song as the answer (the band gives the answer, the model hears only the voice). About 400 songs, artists kept apart.

**Test G result (24 December): NOT passed by the written rule, but the strongest rival so far.** Untrained singers (4 people, 49 recordings): right 73.8 (GAME) against 69.6 (ours), lift 18.9 against 15.7, +3.2 [-0.0, 6.6], better for all 4. New Vocadito singers, note starts: 79.3 against 79.8, -0.4 [-3.1, 2.8]. Hums, right notes: 70.9 against 72.8, -1.9 [-3.1, -0.9] (allowed: 1.5).
Its gain comes from how it judges the PITCH of a note: with GAME's edges and our pitch the lift falls to 13.5 and 18% of the time is silent (we drop notes where the pitch tracker finds nothing). So the weak spot of our note part is pitch, not edges.
Honest consequence: against a public model our finder is not better on untrained singers. The paper must show this row.

**Correction to Test G (same day):** "its gain comes from pitch, not edges" is NOT shown. The arm "GAME edges, our pitch" mostly measured notes that our pitch step throws away (18.4% silent). Still missing: our edges with GAME's pitch. The 4 build singers have been used for many comparisons, so every number on them is a development number, not a final result.

**Test K, exact rules, written 24 December before any training or score (key only; beat is a separate later test):**
- Ear frozen, notes prepared once, only the Key Judge learns. Answer = relative-major class. Arms, 3 runs each: (0) today's judge; (A) + Jamendo voices with the key of the FULL song; (B) the same voices with the key computed from the VOICE's own notes; (C) A + MIR-1K training people (kept apart because of its licence).
- Songs: at most 2 per artist (414 songs at most), key agrees in at least 3 of 4 parts of the song, no rap, enough singing. First look at about 120 to 150 usable songs, then all of them. If more songs do not raise the score, stop.
- Passed when, for A or C: key class on held-out MIR-1K people at least 5 points above today's judge with the same notes, interval over people above zero; AND lift on the build singers not lower by more than 0.5; AND hum key not lower by more than 3 points.
- The idea "the band teaches the voice" is supported only if A is better than B by an interval above zero.
- MIR-1K answers also come from the band, so lift against the true song is the check that we did not only learn the habits of the label maker.

**Output package for the next parts, first version (24 December, `tools/voice_package.py`, tests in `tests/test_voice_package.py`, 6 of 6 pass):** one recording in; notes, key, speed, first beat, kind of voice, chances, and a grid of exactly 16 bars out. Key and speed are marked as estimates, never silent defaults. Repeated bars are marked. Talking gets status `needs_tune`. Tried on 7 recordings (3 singing, 2 hums, 2 talking): all recognised rightly and all fit the planner's format rules as read in its code. The teammates' code was NOT run. Metre is assumed to be 4. Time 8 to 41 s while the laptop was also separating songs. Not in the app before 31 December.
Song separation: at most 414 songs, about 50 s or more each, so about 6 hours or longer (the earlier "2 to 3 hours" was wrong).

**Test G, the missing arm (24 December): our edges with GAME's pitch.** Untrained singers: right 70.8, lift 16.5, +0.8 [-1.1, 2.9] over ours. New singers, note starts 81.0, +1.3 [-0.0, 2.8]. Hums, right notes 73.1, +0.2 [-0.4, 0.9]. Never worse on average, but NOT shown better, so by the written rule our finder stays. GAME alone keeps the highest lift (18.9), so its advantage on untrained singers is not in pitch alone: with our edges most of it is gone. GAME's own edges matter there. (Development singers.)

**Test K, first look (written before training):** 170 songs separated, 101 usable (64 little singing, 3 key not steady, 2 rap), so fewer than the planned 120 to 150. Today's judge finds the song's key class in 39.6% of these voices; the key worked out simply from the voice's own notes agrees in 35.6%. 600 steps, 3 runs per arm, no changes after the scores. Second look = all songs that can be used (about 160).

**Test K, first look, result (101 songs): NOT passed.**
| | key class, singing with words (117 pieces, 8 people) | hum key (30 hums) | lift (4 build singers) |
|---|---|---|---|
| today | 43.6 | 83.3 | 15.7 |
| A song key | 42.7 | 76.7 | 18.4 |
| B voice's own key | 35.0 | 73.3 | 17.4 |
| C = A + MIR-1K people | 45.3 | 80.0 | 18.5 |
C against today: key +1.7 [-12.3, 6.7] (needed +5 and above zero), hum key -3.3 (limit -3, one hum of 30), lift +2.8 [1.8, 4.0]. The lift rose, but it was not the main measure, it comes from 4 often-used development singers (an interval over 4 people is weak), and arm B rose too (+1.8), so the band is not shown to be the reason.
A against B: key +7.7 [1.9, 12.5]. This says that the song's key is a better answer than the voice's own key. It does not make A better than today's judge, so no claim yet.
**Second look, as planned, last one for this idea:** all usable songs, same settings, same rules. If key does not reach +5, Test K is closed as failed. Extra check fixed now: the change from 101 songs to all songs for A and C.

**Test K, second look: waiting.** Stopped by low memory at 174 songs (17:04, 24 December), nothing lost. Continue with `second.sh` steps when about 7 GB is free and big programs are closed.
**Where GAME and our notes differ (`tools/why_game.py`, a look at development singers, not a test):** only ours right 8.1% of the time, only GAME right 11.7%. In 6.9 of those 11.7 points the two are exactly ONE semitone apart; silence explains 0.9. Both start too many notes (extra starts 28% ours, 32% GAME) and cut up 35 to 40% of the true notes. GAME has fewer very short notes (3% against 11%). So the target is choosing the right semitone when an untrained voice slides or sits between two notes, not finding more starts. The two readers are often right at different moments, so there is room in combining them.

**Test K, second and last look, result (24 December, 271 songs separated, 165 usable): FAILED. Test K is closed; do not train the Key Judge on these songs again.**
| | key class, singing with words | hum key | lift |
|---|---|---|---|
| today | 43.6 | 83.3 | 15.7 |
| A song key | 42.7 | 80.0 | 18.0 |
| B voice's own key | 31.6 | 70.0 | 17.8 |
| C = A + MIR-1K | 43.6 | 80.0 | 17.8 |
C against today: key 0.0 [-13.3, 4.2], hum key -3.3 [-11.5, 0.0], lift +2.1 [0.4, 3.8]. 101 to 165 songs changed the key score by 0.0 (A) and -1.7 (C): more songs of this kind did not help.
A against B: key +11.1 [5.0, 15.6]. The song's key is the better answer to learn from, but only because learning from the voice's own key does harm (-12.0); A is not better than today's judge. No claim that the band as teacher improves anything.
Warning about lift: arm B finds the key LESS often and still gains +2.2 lift. So on these 4 singers a higher lift does not show a better key, and the lift gains of A and C must not be presented as success.

**Corrections after checks (24 December, `tools/key_checks.py`):**
- Intervals of Test K now count every person the same: C against today, key -3.6 [-13.3, 4.2]; A against B +9.9 [5.0, 15.6]. With 8 people the test was small: read it as "no gain found", not "proven useless".
- The "warning about lift" above was wrong. On the 4 build singers themselves the new judges find the key class MORE often: today 36.9, A 49.3, B 52.0, C 41.5 (in the first 3: 56.1, 74.9, 78.3, 72.4). But the answer there is made with the same simple key method as the training labels, B is best, and these are development singers. So it stays unproven and does not reopen Test K.
- "The singer slides between two notes" is not supported. The one-semitone cases sit mostly in a few recordings (10 of 49 hold 55%), often all in the same direction, with different tuning values for the two readers: that points to the tuning step of the whole recording. A length-weighted tuning did not fix it (ours lift 14.5 to 14.2, GAME 17.9 to 18.0).
- Song labels look sane: half of the disagreements are one fifth apart, the usual confusion. True key among the first 3 guesses: 67.3% (songs), 61.5% (MIR-1K).
- GAME's authors list MIR-1K among their accompaniment/noise sounds, and their own training voices are private.

**Test R, route by kind of voice, rule written before the score:** singing goes to GAME, humming to our finder. Unseen measure: notes with right start (50 ms) and right pitch (50 cents) on the 15 held-out Vocadito singers, mean over the two annotators, F1. Routing is adopted for the package when GAME is not worse: difference above -3 at the lower end of the interval. "GAME is better" may only be said when the interval is above zero. This is a usable part made by others, named openly, not our novelty. Our finder learned from other Vocadito singers, which favours ours.

**Test R result (24 December): PASSED as "not worse".** 19 recordings, 15 held-out singers, right start and pitch: ours 68.4, GAME 71.4, difference +3.0 [-1.3, 9.1], better for 9 of 15. Not shown better. The two human listeners agree with each other 72.2. Routing singing to GAME may go into the package; NOT built yet, the owner decides about using others' model. Weak point: the kind recogniser called 2 of the 19 sung recordings speech.
Package: repeats now use 1, 2, 4, 8 or 16 bars; bars left out are reported; 7 of 7 tests pass.
**Key:** no more training for it. Next: starting chord from the user, or offer the first 3 guesses (true key among them 61.5% on MIR-1K, 67.3% on songs).

**GAME built into the package (24 December, owner said yes; `tools/game_notes.py`, `tools/game_worker.py`, `tools/voice_package.py` 0.2).** Singing: GAME; humming and talking: our finder; if GAME is missing, our finder answers and a warning says so. Fixed random seed: the same recording always gives the same notes. Integration check: start and pitch on the 15 held-out singers 71.1 (Test R 71.4), +2.7 [-1.8, 8.6] over ours, still not proven better. Two runs of GAME with different seeds share 87 to 92% of the notes, our helper and the tested run 89%, so the difference is GAME's own randomness. 9 of 9 package tests pass. Not in the app, not run with the teammates' parts.
Open: 1 to 3 sung bars are left out when repeating to 16 (needs Pasan's opinion); speech/singing mix-up in 2 of 19; key.

**Listen page (24 December, owner's wish: users who know no music terms).** `Run-Listen.ps1`, http://127.0.0.1:8526, `tools/listen_app.py`, `web/listen.html`, `tests/test_listen_app.py` (6 tests). The system picks the key itself; the person hears the result and may tap "Sounds good" or "Try another" (3 keys that share no scale). Musical words only under "Advanced". The choice goes into the package as `user_by_ear`. Recordings stay local and can be deleted on the page. Checked in a real browser with a pretend microphone, a file, all buttons, phone size and dark mode. Real GAME: 36 s for one sung recording, 3 s for a hum. The demo app is unchanged.
**Warning from the literature, seen only in a second-hand summary, read the original before citing:** Wolpert 2000: only 5 of 40 listeners without music training could clearly tell that singer and accompaniment were in different keys. So choosing by ear may NOT fix the key for beginners. Not tested by us. Prior art for the app idea: MySong (Microsoft, CHI 2008) already let 13 people without training make accompaniments for their singing.

**Has "do beginners notice a wrong key?" been studied? YES (checked 24 December).** Main source read in full text: Wolf & Wuest 2026, https://doi.org/10.5964/jbdgm.225 ; the older papers only through it.
- Wolpert 2000: musicians 100%, others 40% noticed (a blog counts only 5 of 40 as conclusive). Kopiez & Platz 2009: experts 58%, amateurs 18%; told to listen to the fit 62%, not told 24% (all listeners together). Hamamoto et al. 2010: free answers 74% musicians, 20% others; after a short training beginners were about as good as musicians; the clash was rated less correct and less pleasant.
- Every one with an amount we could confirm shifted the music by a WHOLE STEP, with professional or instrumental performances. Studies with all 12 shifts (probe tones) used trained listeners.
- MySong patent (Microsoft, US7705231B2, filed 2007): sorted list of likely keys, the user clicks another one and gets new chords. So "Try another" is not our idea.
**Not found in our searches (not proof that it does not exist):** how much beginners mind DIFFERENT key mistakes (fifth, relative, half step), with untrained or their own singing, with the mistakes a real system makes, and a system that picks its key by that. Key mistakes of today's judge: songs 45 of 100 one fifth away, MIR-1K 17 of 66.
Possible question: "Which key mistakes do untrained listeners mind when they hear untrained singing, and does choosing the key to avoid those mistakes sound better than choosing the most likely key?" Needs listeners. Owner has not decided.
Design lesson: ask directly whether voice and music FIT, and give one short example first.

**FIT TEST, pilot, written 24 December before anybody listened** (`tools/fit_stimuli.py`, page http://127.0.0.1:8526/fit-test, answers in `results/fit_test/`).
- Question on every clip: "Do the voice and the music fit together?", 1 (not at all) to 5 (completely). One fitting and one clashing example first, from another recording.
- 6 Vocadito singers (1, 2, 11, 12, 27, 37; own voices unchanged; key worked out by our key judge and the simple method from each annotator's notes; NO person has confirmed the keys), notes from the human annotators, at most 13 s. Six keys each: right; a fifth up; a fifth down; a whole step away; a half step away; six half steps away. Chords are chosen again inside each key, exactly as our system would after such a mistake. Same speed, loudness and band; music tuned to the singer. 36 clips + 4 repeats, random order, never the same singer twice running. The listener is not told the key.
- The pilot with the owner only asks whether the TEST works. It works when (1) right key minus six half steps away is at least 1.0 and (2) the 4 repeats differ by at most 1.0 on average. One listener who knows the project can not answer the research question.
- Main comparison for later listeners: fifth mistakes against whole-step mistakes, and right key against fifth mistakes, per listener, interval over listeners.
- Correction, 24 December, before anybody listened: share of sung time inside the scale for right / fifth up / fifth down in the clips: singer 1 .89/.75/.89, 2 .89/.72/.89, 11 .94/.86/.91, 12 .96/.99/.77, 27 .90/.78/.78, 37 .94/.85/.81. So for 1, 2, 11 and 12 a neighbour key explains the notes about as well. A musician must confirm the keys before the main study, because right key against fifth is a main comparison there. The pilot rule (right against six half steps) is not affected. Clips not changed.
- Vocadito singers have varying levels of training; this is not proven to be untrained singing. The main study needs voices that match the question.
- Limit: a clear key was needed, so these singers are probably steadier than our weakest users.

**FIT TEST, first look at the owner's half-done pilot (19 of 40 clips, 24 December).** No decision: too few answers. Right 3.33 (3 clips), fifths 3.57 (7), whole step 2.50 (2), half step 2.25 (4), far 3.50 (2: a 5 and a 2); one repeat, same answer. The answers were read before the test was finished, and the owner was told the averages. The pilot rules stay as written. A half-done test can now be continued (`/fit-test?go=ID`).

**FIT TEST pilot, finished by the owner (40 of 40, no music lessons, 24 December): THE TEST DID NOT PASS.** Rule 1 failed: right 3.67 minus far 3.17 = 0.50 (needed 1.0). Rule 2 passed exactly at the limit: repeats differ by 1.0 on average (0, 1, 1, 2). Near keys 3.67, whole step 3.17, half step 2.83. Averages per singer run from 2.5 to 4.3, more than the averages per key (2.8 to 3.7): the 1-5 score seems to follow the singer more than the key. The early gap (first 19 clips) became smaller in the last 21. The owner saw the half-way averages, so the second half was not blind. One listener: this does not show that beginners can not hear it.
Do not give this version to more people. Idea for version 2 (not built, owner has not decided): the same singer twice with different music, "which one fits better?", so the singer cancels out; new rules before anybody listens; at least one musically trained listener to check that the clashing clips really clash.

**FIT TEST version 2, A or B, written 24 December before anybody listened** (`tools/pair_stimuli.py`, `tools/pair_test.py`, page http://127.0.0.1:8526/pair-test, answers in `results/pair_test/`).
- Question: "Which one fits better, A or B?" Same singer, same words, same voice level, same music level, same start and speed; only the music differs. Forced choice, both must be heard. Music 3.5 dB louder than in version 1.
- 6 singers x 4 pairs = 24. CLEAR pairs (12): right against the same music moved a half step, and right against the same music moved six half steps. RESEARCH pairs (12): right against near key (a fifth), near key against whole step; chords chosen again inside each key, as the system would. Near key and whole step lie on the same side, so their order survives a key label that is wrong by one fifth. 4 clear pairs come again with A and B swapped: 28 in all. Balanced sides, never the same singer twice running, a repeat at least 6 pairs later.
- Who decides what: a MUSICALLY TRAINED listener with at least 10 of 12 clear pairs (guessing: 1.9%) and at least 3 of 4 repeats the same = the clips are valid; if not, fix the clips. The OWNER only checks that page and question can be used; the score is written down but decides nothing. Owner low and trained listener passes = go on. No redesign on the owner's score alone. In a later study no beginner is left out for missing clear pairs.
- Right against near is reported as "chose the labelled key", never as right or wrong: keys are not confirmed by a person.
- Clips made: 11 to 13 s. Share of sung time on a chord note, right against half step / six half steps: at least .56-.13, .50-.15 and .55-.19 for the weakest singers, so every clear pair differs by .35 or more. Limit: singer 11 has only one chord change (the recording is 13 s long; wanted 2 or more).
- Limit: the right clip is heard in three pairs per singer, most others in one, so getting used to it could favour it. Main study: different excerpts.

**TEST S, singing mistaken for talking, written 24 December before any number was made** (`tools/kind_fix.py`). The demo app's recogniser (`src/bpdr_sts/voice_kind.json`) is frozen; a new one lives beside it and only `voice_package.py` uses it.
- Choices: A today's (biggest chance wins). B today's model, but "talking" only when its chance is at least c. C trained again with MIR-1K added (19 people who read and sing the same songs), with c. D = C plus the Jamendo voices (singing only), with c.
- Choosing uses only NUS-48E, HumTrans training hums and MIR-1K, always with the tested person left out of training (NUS: also the song). c = the highest value (steps of .05, at most .95) that still finds at least 97% of the talking clips in NUS and in MIR-1K. Fewest tunes called talking wins (average of the collections' rates); within 1 point the simpler one.
- One look at the end: all 40 Vocadito recordings (29 singers, never used for training or choosing here, but known before: 7 of 40 called talking on 9 s pieces), read exactly as the package reads them. PASS = at most 2 of 40 called talking, and at least 97% of talking still found in NUS and in MIR-1K, and hums not worse than today.
- This is engineering, no novelty.

**TEST S result (24 December): PASSED, exactly at the limit.** Tunes called talking / talking found, people left out: A today 3.0% (NUS 3.5, MIR 5.5, hums 0) / 100, 100; B (.65) 0.8% (0.7, 1.8, 0) / 98.6, 99.1; C (.60) 0.3% / 97.9, 99.1; D (.55) 0.3% / 97.9, 98.2. B chosen (within 1 point, simpler; no new training). Final look, 40 Vocadito recordings: 6 called talking today, 2 with B (numbers 20 and 30, chance of talking .94 and .76). Price: about 1 of 100 talking clips is now taken for a tune. Correction to the plan: B needs no weights file, it is `TALK_FROM` in `tools/voice_package.py` (0.3). Demo app unchanged. Of 271 Jamendo pieces 205 were used in D (54 without enough voice, 12 skipped as too slow).

**TEST H, harder recordings, written 24 December before any run** (`tools/hard_test.py`, version `voice_package/0.3`, results in `results/hard_test/`).
- 24 recordings: 12 sung (Vocadito, one per singer, singers our finder never learned from) and 12 hums (HumTrans songs kept out of training, 2 per singer; the six hummers themselves were in training). Read by the whole package from a 16-bit file, as for a real user.
- 10 ways: clean; vacuum cleaner, rain, clock ticking (ESC-50, voice 10 dB above the noise); quiet (30 dB down); too loud (12 dB over, cut off); telephone band (300 to 3400 Hz); echo (0.6 s room, made by us); first 5 s; first 3 s. The damage is made by us, so this measures sturdiness, not proof for real rooms.
- Score: right notes = start within 50 ms and pitch within 50 cents (sung, mean of both annotators) or the right semitone in any octave (hums), F1. For short pieces only the notes inside the piece count, compared with the clean reading of the same piece of time.
- A way is GOOD ENOUGH when (1) nothing crashes, (2) at most 2 of 24 get no music (asked again or called talking) beyond the clean ones, (3) the right-note score of the rest falls by at most 10 points against their own clean reading, for sung and for hummed separately. The key is written down (same relative-major class as clean) but decides nothing.
- One look; the weak ways become the repair list. Any repair gets its own rule and other recordings.

**TEST H result (25 December, one look, 240 runs, no crash).** Fall = right-note points lost against the clean reading of the same recording.
| way | extra without music (of 24) | fall sung | fall hummed | same key as clean % | good enough |
|---|---|---|---|---|---|
| clean | 0 | 0.0 | 0.0 | 100 | yes |
| vacuum | 0 | 1.1 | 5.1 | 79 | yes |
| rain | 4 | -1.9 | 4.1 | 90 | NO |
| clock | 4 | 7.5 | 20.8 | 90 | NO |
| quiet | 12 | None | 2.5 | 92 | NO |
| too_loud | 0 | -2.2 | 2.8 | 88 | yes |
| telephone | 0 | 1.2 | 0.3 | 88 | yes |
| echo | 0 | 0.2 | 1.8 | 92 | yes |
| first_5s | 0 | -2.6 | -0.3 | 54 | yes |
| first_3s | 7 | -1.8 | 0.0 | 53 | NO |
Repair list: (1) quiet: 12 of 12 sung got "fewer than five notes"; GAME was given the original quiet file, not the levelled one. (2) rain and clock: 4 of 12 sung called talking; clock also costs hums 20.8 points. (3) 3 s is too short for 7 of 24; asking to sing longer is right, but 2 of the 7 are told they talk. Also: 5 s keeps the notes but the key agrees with the longer reading in only 54%.
**Repair 1, rule before running:** when the file's peak is under .1, GAME gets a copy with the peak at .5 (gain only; louder files untouched, so Test R stays valid). Checked on 8 other sung recordings (Vocadito 1, 3, 6, 8, 10, 13, 14, 18) 30 dB down (`tools/hard_test.py quiet`). PASS = at least 7 of 8 get music and right notes fall by at most 10 points against clean.

**Repair 1 result (25 December): PASSED.** Quiet singing: music for 8 of 8 other recordings, right notes fall -0.1 points. In `voice_package/0.4`.
**Listening test, who touched it (25 December):** answers of `8cffbaaa9d5f4c37` are not used (`results/pair_test/not_used.json`): 27 of 28 arrived in one second. Another AI tool on this computer (Antigravity) edited `tools/pair_test.py`, `web/pair-test.html` and its test at 00:04 (both clips must now be heard to the end; harmless, kept) and serves port 8526 since 00:20. Every listening result must be checked for real listening times and the owner must confirm that a person gave it.

**REPAIR 2, rain and clock, written 25 December before building** (`tools/clicks.py`, `tools/noise_fix.py`). Seen on Test H recordings (now development only): ticks cut held notes (36 found, 22 true); noise breaks the voice into short pieces, which looks like talking.
- **2a, ticks:** a short broadband click is replaced by the sound around it (middle value over time, only in frames where most high bands jump together). Nothing happens when no clicks are found. Settings chosen on 20 HumTrans hums (kept out of finder training, not in Test H) with the Test H clock. One look: the other 19 hums, ANOTHER clock recording (ESC-50 2-119748-A-38), 10 dB. PASS = notes fall at most 10 points against clean, and clean hums lose at most 1 point.
- **2b, talking:** T = today's numbers with another limit; N = trained again with clean and noisy copies (rain, clock, vacuum, breathing of Test H at 10 dB, ticks removed) of NUS, HumTrans, MIR-1K. Chosen with the person left out and OTHER noise recordings (ESC-50 validation takes): highest limit with at least 97% of clean and 90% of noisy talking found; fewest tunes called talking, simpler within 1 point.
- One look for 2b: all 40 Vocadito songs, clean and with the other rain and clock takes (12 of them were in Test H with the first takes). PASS = at most 2 of 40 clean, at most 4 of 40 with rain and at most 4 of 40 with clock called talking. Before: about a third with noise.
- Known methods (median filter for clicks, training with noise); no novelty.

**Repair 2a stopped in development (25 December); the one look was not used.** 20 hums: clean 55.4, clock 38.5, best with the click remover 42.3 (needed about 45 or more). The clock is not a click: it rings for about 0.15 s with most energy at 1 to 2 kHz and below 500 Hz. Remover taken out of the package. A real repair means training the note finder with such sounds (later). For 2b this means: no tick removal; vacuum and breathing are used for training only.

**Repair 2b result (25 December): FAILED, not used.** Choosing (person left out, other noise takes): T at .75 calls 3.4% of tunes talking, N at .40 2.0%, so N by the rule. One look, 40 Vocadito songs, called talking before / now: clean 2 / 3 (allowed 2), rain 13 / 4 (allowed 4), clock 6 / 7 (allowed 4). The component keeps `TALK_FROM` .65. Vocadito has now been looked at twice for this question: do not use it again to judge a talking repair. The same songs fail each time (20, 26, 30), so the ten numbers themselves are the limit, not the noise alone.
Cheapest way forward: do not refuse when unsure. Between a clear yes and a clear no, make the music and ask "Were you talking?" (no training needed, works for every noise).

**Listening test `f9d77d324f6b4a24` (finished 25 December 01:04): not used.** 24 of 28 answers came about 0.1 s after the second clip ended, with the same time for every pair of a singer; no person is that regular. So there is still NO result of version 2 from a person. Do not quote its numbers. A later study needs the researcher in the room.

**"Make the music when unsure" built (25 December, `voice_package/0.5`).** Talking is refused only from chance .95; from .35 to .95 the music is made, `kind.maybe_talking` is true, a warning goes into the package and the page shows "I was talking" (then status `needs_tune`, kind speech, source user, so the next parts do not take speech for a tune). Limits set on the building clips, so these are development numbers (110 + 48 talking, 110 + 48 sung, 105 hummed; clean / other rain / other clock): tunes refused 0 / at most 0.9% / 0; talking that got music WITHOUT the button 0 / 0 / 0; talking that got music with the button 6 to 10% / 0 to 3% / 5 to 15%; the button also appears for about 6% of clean sung clips, 29 to 37% with rain and 13 to 26% with a clock. NUS was in the recogniser's training, MIR-1K was not. Browser check: real talking refused, song 30 (refused before) gets music and the button. Clock ticks still add notes to hums (open).

### SAFE NOTES: how much harmony to play when the key is in doubt (26 December, owner: "we need a proven new method for the paper")

**Question.** We cannot find the key much better. Can we use the doubt instead: play only notes that are right under all likely keys, and leave out the risky ones? Different from the failed 'all readings' test (23 to 24 December), which always played full chords.
**Trap:** playing less always lowers wrong notes. Every comparison is at EQUAL fullness (same number of notes played).
**Feasibility check, rule written before any score (`tools/safe_notes.py`), saved files only:** the 165 usable Jamendo pieces of Test K (development data now, seen before), today's Key Judge, one chord every 2 s of singing. Wrong = a played note outside the scale of the song's key (estimate from the band's sound). Chances softened by one temperature, fitted on the other half of the songs. All arms use the same chord score: share of sung time on the chord minus expected number of wrong notes.
- Simple rivals: top key, thirds dropped evenly; THRESHOLD (thirds dropped in the least sure pieces); FOURTH AND SEVENTH (drop the 4th and 7th note of the top key's scale, least sure pieces first: the notes that differ between neighbour keys).
- Ours: (A) top key's chords, notes dropped by risk; (B, main) chords and dropped notes both by risk.
- **Go on only if B at 85% fullness has at least 1.5 points fewer wrong notes than the BEST simple rival, interval over artists above zero, and chords fit the sung notes at most 2 points worse.** Otherwise stop, no tuning.
- If it goes on: score against the notes of the real band, then freeze, then one look at songs that were never separated or scored (artists not in the first 271).
Risk and expected loss are known tools and are named so; three first searches did not find this use, a wider search is needed before any claim.

**Feasibility result (26 December): PASSED.** 165 pieces, 128 artists, top key right 39.4%. Wrong notes at 85% fullness: evenly 13.7, THRESHOLD 12.6, FOURTH AND SEVENTH 12.7, A 9.5, B 9.1; B against the best rival 3.5 fewer [1.3, 6.0]. At 70%: 10.5 against 7.3, 3.3 fewer [0.5, 6.4]. With all notes 14.7 against 13.5, 1.3 [-0.3, 2.9], not clear. Fit to the sung notes 71.1 and 75.5.

**Attack on this result, rule written before running (`tools/safe_notes_band.py`), same pieces, same settings.** Rivals that were missing: SILENCE (all notes of the least sure pieces go first), SUNG ONLY (notes not sung in those 2 s go first, least sure pieces first), SUNG SHARE (notes sung least in the whole piece go first; no key model at all). Second measure from the real band's sound, without any key label: a played note is wrong when it is among the 5 weakest of the 12 notes in the band's sound over the same 2 s. **B stays alive only if at 85% it beats the BEST of all six rivals on BOTH measures, at least 1.5 points and interval over artists above zero.**

**Attack result (26 December): FAILED by the written rule, so B in this form is stopped.** At 85%: outside the song's scale, best rival THRESHOLD 12.6 against B 9.1, 3.5 fewer [1.3, 6.0]; weak in the real band, best rival SUNG SHARE 24.5 against B 24.7, 0.2 more (difference -0.2 [-2.0, 1.6]). At 70% the same picture (3.3 fewer [0.5, 6.4]; +0.2 [-2.1, 2.6]).
Diagnosis after the fail (`tools/safe_notes_why.py`; explains, does not change the result): even the TRUE key improves the band measure only from 26.9 to 23.6 with full chords, so 1.5 points was about half of all possible gain. Dropping by risk does not raise it with the true key either (23.6); dropping what is sung least does (21.3). So the two rules remove different faults: risk removes notes outside the scale, sung share removes scale notes the band does not play. The scale answer is itself an estimate from the band's sound.
**Allowed next, only as a NEW rule on NEW songs:** one version using both (risk and sung share), fixed on these 165 pieces, frozen, then one look at new songs. (Checked: the 143 songs left of the 414 are all rap or have an unsteady key, so they cannot be used. Outside the 414 there are 194 songs by 58 artists never used here, before the key and singing checks; main test on these, artists counted equally. A further 1,061 unused songs are by artists already used: second evidence only.) It must beat THRESHOLD, FOURTH AND SEVENTH, SUNG SHARE and also a simple mix of top key and sung share. No claim before that; people must still judge the sound.

**SAFE NOTES 2, written before running (26 December, owner: find what failed, aim for a method that can be published; `tools/safe_notes2.py`). DEVELOPMENT on the same 165 pieces.**
First, where the wrong notes come from: played notes weak in the band, split into outside / inside the song's scale, and by reason (key or chord).
Then one learned answer to "how likely is it that the real band does not play this note now?" (logistic regression, 5 parts, every artist scored only by a model that never saw that artist). Three versions with the same learning, chord choice and dropping:
- NO KEY: only what was sung (share in these 2 s, the seconds around, the whole piece).
- TOP KEY: the same plus the place of the note in the top key and how sure that key is.
- DOUBT (ours): the same plus the place of the note under ALL keys, weighted by their chances.
**Ready for the final test on new songs only if, at 85% fullness, DOUBT (1) beats the best of the six old rivals by at least 1.5 points on the scale measure and at least 1.0 on the band measure (the true key itself gains only 3.3 there), both intervals over artists above zero; (2) beats TOP KEY on at least one measure with interval above zero and is not worse on the other (point difference above -0.3).** If only (1) holds, the gain comes from learning, not from the doubt, and the doubt may not be claimed. 70% is reported too.

**SAFE NOTES 2 result (26 December): NOT ready.** At 85%: scale, DOUBT 10.6 against THRESHOLD 12.6, 2.0 fewer [0.2, 3.8]; band, 24.5 against SUNG SHARE 24.5, 0.1 [-1.6, 1.7]; against TOP KEY scale 1.1 fewer [-0.5, 2.8], band 0.5 MORE [-0.8 to 1.9 more]. Learning did not help the simple version B (scale 9.1). Not used further.
**What failed:** of 26.6 weak notes in 100, 19.3 are inside the song's scale and 7.3 outside. So the band measure judges mostly the choice of chord, which Safe Notes does not touch.
**Narrower claim, chosen AFTER seeing this, so the Jamendo pieces cannot prove it:** "at the same amount of music, Safe Notes plays fewer notes outside the song's key than simple rules". Band measure stays as a second measure and is always reported.
**First repeat on other people, rule written before running (`tools/safe_notes_mir.py`):** version B frozen, temperature 1.7 (from Jamendo), the 117 saved MIR-1K pieces (8 people; used before for key tests, never for this idea). Repeats if at 85% B has at least 1.5 points fewer wrong notes than the best of the six rivals and the interval over people is above zero. Real hums of development songs (written key) are shown as information only. If it does not repeat, no final test on new songs.

**First repeat, result (26 December): REPEATED.** MIR-1K, 117 pieces, 8 people, top key right 43.6%, version B frozen. Notes outside the song's key at 85%: best rival SUNG ONLY 20.2, B 17.1, 3.0 fewer [1.0, 6.2], 7 of 8 people better; at 70%: SILENCE 16.5, B 13.9, 2.5 fewer [1.0, 5.2]. At 100% no clear gain (0.9 [-2.7, 5.1]): the gain comes from leaving notes out. Limits: 8 people; the key answer is estimated from the band; not a fresh dataset for this project, only for this idea.
**Hums (information, 30 pieces, key already right 73.3%):** 8.1 against 6.0, 2.1 fewer [-0.6, 6.4] at 85%; at 70% SILENCE is better (3.7 against 4.7). No gain shown for humming.
**Closest older work now known:** Yamaha US5412156A (1993, keyboard): one provisional key, tension notes moved to chord notes until the key is definite; no chances over several keys, no notes left out (page read in part, rest from a summary). So "play safer when the key is unsure" is OLD. What we did not find: choosing each note by its chance of being right over all likely keys, for a sung input, tested against simple rules at equal amount of music. Risk and expected loss are known tools. In B the chords also come from this risk, but the simpler version A is about as good.
**Final test, to be written in full and frozen before any new song is opened, after 31 December:** version B as it is, temperature 1.7, new artists only, main measure notes outside the song's key at 85%, same six rivals, same pass rule (1.5 points, interval above zero); band measure always reported. Then a listening test with people.

**With-and-without comparison on the listen page (26 December; `tools/safe_mix.py`, button "Compare with and without Safe Notes").** Same voice, chords, drums and note loudness; one version only lacks the risky notes. A and B in random order, told after the answer; the answer stays beside the recording (`compare.json`) and is deleted with it. Uses version A (the page's own chords), not B, so that nothing else differs. One recording cannot be cut to 85% fairly, so a fixed limit is used: a note goes when its risk is above .365, which keeps 85% over the 165 Jamendo pieces. **Half of those pieces lose nothing, 17% lose more than a third**; the page says so when nothing was left out. This is for trying, not a listening study: the full version also has more notes, so a real study needs a third version with the same number of notes left out by a simple rule.

**Demo check (26 December, app 8525, nothing changed).** Its 10 test files pass; started with `Show-Panel.ps1` in 16 s; hum, singing and talking through a pretend microphone work (3 to 7 s); silence and a one-second take give a clear message; 13 slides and 6 sounds work without internet. Heard as a tune: 9 of 9 hums, 4 of 5 singers; the correction button works. Not checked: a real microphone, the older app (8505). Risk: the Python environment points into the Codex cache folder. Checklist: `documentation/Demo_Checklist_31_December.md`.

### COMPONENT 1 INSIDE ITS OWN AREA (26 December, owner: must be unique, no overlap with the other members, Vishwa's part cannot change)

**Scope found by reading the signed proposal, the shared code and Notion:** we hand over ONE sound file of the same length and timing (`accepted.wav`), nothing else. Notes, key and beat are Vishwa's; chords are Pasan's and Rahul's. **Safe Notes is therefore not our novelty; its final test is cancelled and the unused songs stay unused.** Rules: Notion page "Component 1 scope rules".

**New question:** Vishwa's note reader is fixed. Can a small repair of the voice make that reader read the sung notes better, with much less change than tuning the whole voice? Aim at the READER's mistakes on notes that were sung, not at guessing what the singer meant (closed in November).

**CEILING TEST, rule written before running (`tools/reader_ceiling.py`).** Vocadito, 40 recordings, first 20 s, both human note lists (heavily used data, so development only). His `analyze_vocal` unchanged. Versions of the voice: original; rebuilt by WORLD without change; whole recording moved to standard pitch; every steady part snapped to the nearest semitone; pitch flattened to the TRUE notes (ceiling); pitch flattened to the notes of our own finder. Score: start within 50 ms and right pitch, F1, mean of both lists. The labels are moved by one tuning offset per recording (from the labels) so that all versions are judged on the same standard-pitch grid; versions that are not retuned are also scored with the best whole offset taken out of the labels in their favour (labels rounded at sung pitch), and the better of the two counts for them.
**Stop if the true notes gain less than 5 points of F1 over the original, or our finder's notes less than 3.**

**CEILING RESULT (26 December, 40 recordings, 29 singers): PITCH REPAIR CLOSED by the rule.** Start+pitch F1: original 31.8; WORLD rebuild 32.3; whole recording to standard pitch 33.8 (+2.0 [-0.2, 4.1]); snapped 30.0 (-1.8); pitch flat to the TRUE notes 34.4 (+2.6 [-0.6, 5.6], needed 5); flat to our notes 29.5 (-2.3). Our finder's notes themselves 68.3. Even perfect pitch repair hardly helps this reader; its main fault is WHEN notes start.

**What the fixed reader gets wrong (26 December, untouched Vocadito, 1,140 human notes, `tools/reader_mistakes.py`):** right 39%, right pitch but start more than 50 ms early 23% or late 19%, wrong semitone 10%, not read 5%, repeated note not split 4%. On clean test tones the start moves by about 25 to 60 ms when only the loudness just before or after the change of note is lowered for 60 to 90 ms; silence up to 180 ms does not split a repeated note.

**LOUDNESS SHAPING, rule written before building (`tools/reader_shape.py`).** Pitch and timing of the voice are never changed. Around a note change the loudness is lowered a little: just before it (at most 18 dB, 90 ms) when the reader starts the note late, just after it (at most 12 dB, 70 ms) when it starts early. The amount is found by running his reader again and again (4 rounds); an edit that does not bring the start at least 10 ms closer is taken out; if the whole result does not agree better with our inside notes, the original is handed over. Where the note changes are comes from our own finder on the original (inside hint, never handed over).
Compared with: original; the same edits put at the wrong note changes (shuffled); one fixed edit without the loop; evened loudness (simple tool); pitch flattened to the same notes (from the ceiling test); and, as an upper limit, note changes from human list 1, scored on list 2 only.
Development data = Vocadito, first 20 s. **Goes on only if all hold:** start+pitch F1 at least 5 points over the original with the 95% range (by singer) above 0; at least 3 notes helped for each note harmed; better than the shuffled edits and than flattening the pitch. The pitch ceiling rule above stays as it is and decides only about pitch repair. A pass here is NOT proof: a final test on labelled singers never used for this is needed, chosen before any tuning.

**LOUDNESS SHAPING RESULT (26 December, development data, first version, nothing tuned): PASSED all conditions.** 40 recordings, 29 singers, 797 edits on 1,666 inside notes, 10.7% of the sound lowered by more than 1 dB, pitch and timing untouched. Start+pitch F1 of Vishwa's unchanged reader: original 31.8; **shaped 42.8 (+11.0 [8.9, 13.1], 29 of 29 singers up, 479 notes helped, 61 harmed)**; same edits at wrong note changes 34.9; one fixed edit without the loop 36.9; evened loudness 34.4; pitch flat to the same notes 29.5; note changes from human list 1 scored on list 2 +12.1 [10.4, 13.9]. NOT proof yet: Vocadito is much used and our finder guides the edits. **Correction the same day:** the helped/harmed count had used the standard-pitch grid for versions that keep the sung pitch. On one fixed grid per version (`tools/reader_rescore.py`): original 31.5, shaped 42.4 (+10.8 [8.7, 13.0], 29 of 29 up, helped 519, harmed 73 = 7.1 to 1), wrong places +3.1, no loop +5.1, evened +2.6, pitch flat -3.0. All conditions still hold; these are the numbers to quote. Next: how it sounds, another reader, the final test on singers not used for this.

**GENTLEST SETTING, rule before running.** One recording for each of the 29 singers. Deepest cut before / after a note change: 18/12, 12/8, 9/6, 6/4 dB, all with 2 rounds. Take the gentlest that keeps at least 75% of the gain of the first version (18/12, 4 rounds) on the same recordings. If none does, keep the first version.
**OTHER READERS, rule before running.** The same shaped files, no new loop, read by pYIN with a 2048 window and by GAME (work of others). Mean change by singer: range above 0 = the shaping also helps that reader; mean not below -1 point = harmless; lower = say openly that it is an adapter for his reader only.

**GENTLEST SETTING RESULT:** 29 singers, original 31.6, first version +10.6. Two rounds: 18/12 dB +10.3 (97%, 12 s a clip), 12/8 +7.7 (73%, just under the limit), 9/6 +5.8, 6/4 +4.3. **Chosen by the rule: 18/12 dB, 2 rounds.**
**OTHER READER RESULT (pYIN, window 2048, no new loop):** 46.5 to 46.3 (-0.2 [-1.1, 0.8]): harmless, no help. **So this is an adapter for a fixed reader, not a generally better recording. Also to be said openly: the shorter window alone (46.5) is better than shaping for his window (about 42); the method matters only where the reader cannot be changed.** GAME: running.

**FINAL TEST ON SINGING, chosen before any score.** VocalSet song clips (3 songs, straight and vibrato, 20 trained singers, CC BY 4.0) with the note times of Annotated-VocalSet (another team, half automatic from a pitch line and checked by hand, CC BY 4.0), fetched 26 December into `datasets/vocalset_songs`; only a scale exercise was opened to learn the format. Main labels: `extended_4` (start = middle of the slide between notes); the other three are shown too. Our finder never used VocalSet. Limits: trained singers, three known songs, labels partly made with a pitch follower.

**The component (`tools/hand_over.py`, 26 December):** recording in, `accepted.wav` out (22,050 Hz, one channel, same length) or "please record again"; `tests/test_hand_over.py`, 10 pass. On 29 development singers it repeats the experiment: 31.5 to 42.4 (+10.9, 28 up, 1 down), about 11 s a clip, 10.4% of the sound softened. Rules of the final test: `declarations/component1_song_test.json` (103 clips; 12/8 dB declared as second version). GAME check paused for speed, to be finished. Sound check by people: `results/ear_check/index.html` (12 pairs, 6 of them the same sound twice).

**FINAL TEST ON SINGING, one run, one look (26 December): NOT PASSED.** 103 clips, 19 singers, 2,322 labelled notes, 4.6% of the sound softened. Start+pitch F1: as it is 28.5; component 30.9, **+2.4 [1.2, 3.6]; the rule needed 5**. The other three conditions held: 155 notes helped, 38 harmed (4.1 to 1), 16 singers up and 2 down, better than wrong places by 2.1 [1.0, 3.2]. Gentle 12/8 dB +1.8 [0.9, 2.8]; no loop +1.1. Other label versions: +1.0 [-0.5, 2.7], +3.1 [2.0, 4.3], +1.2 [0.0, 2.6]. His reader with half the window: 28.2, so on these singers the shorter window does not help either. Never repeat or tune on these clips.
Why smaller (looked at afterwards, explains only): trained voices with vibrato; his reader reads 48 notes for 23 labelled ones; our inside notes score only 44 here (68 on Vocadito); the label versions agree with each other 72 to 80%.

**HUMMING, development check, rule before running.** The 51 practice hums of singers our finder was trained on (dev songs), so optimistic. Labels: published corrected times, pitch = the pitch really hummed in each note, rounded. The component as frozen. If the gain is under 5 points or under 3 helped for each harmed, no final humming test is made and the component stays off for hums. If it holds, one declared final test on M03, M04, M05 may follow; it will be reported together with the failed singing test.

**HUMMING, development result (51 practice hums, 26 December): held.** As it is 46.8, component 54.4 (+7.6 [5.7, 9.9], 43 up, 2 down, helped 123, harmed 6); no loop +5.8 (loop better by 1.9 [0.9, 2.9]); wrong places +4.1; his reader with half the window +4.8. With start times made another way (librosa-supported labels) the gain is +8.3 [6.7, 10.0], so it is not only our finder's label habit. **Version 1.1: only hums are changed; singing is handed on as it is, because the singing test did not pass.** Version 1.0 kept in `results/component1_song_test/hand_over_1.0.py`. Final humming test declared: `declarations/component1_hum_test.json` (main = 59 clips of M04 and M05 whose published times follow the score; all 94 shown too).

**FINAL TEST ON HUMMING, one run, one look (26 December): PASSED, all six conditions.** Main set: 59 clips of two unseen hummers, 1,494 notes. As it is 45.2, component 1.1 **54.8, +9.6 [6.8, 12.1]** (M04 +5.5, M05 +13.7), 140 notes helped, 11 harmed (12.7 to 1); better than wrong places by 5.6 [3.3, 7.8] and than no loop by 1.6 [0.6, 2.7]. All 94 clips with published labels: 32.7 to 38.0 (+5.3 [4.1, 6.6]), M03 0.0 (6 clips, times on the wrong notes, all heard as singing).
**Say with it, always:** (1) the singing test of the same method did NOT pass (+2.4, needed 5); (2) two or three male hummers, no claim about people in general; (3) his reader with half the window does better without us (58.9 against 54.8, -4.1 [-8.5, 0.0]): the method is for a reader that cannot be changed; (4) the loop adds only 1.6 to 1.9 points over one fixed edit: most of the gain comes from knowing where to soften; (5) 45 of the 94 hums were heard as singing and left unchanged by the rule of version 1.1; (6) our own note finder steers the edits and had been scored on these files before. Never repeat or tune on these clips.
**Whole system in a scratch copy of the shared demo (`tools/shared_demo_check.py`, nobody's files changed):** one practice hum went through all stages to `combined.wav`; the learned models of the second part gave the same class for 98% of the frames. Beats and key were given by the check, because the shared demo takes them from saved data. Version 1.1.1 only changes a log text (no "kept the original" message); the sound is the same.
**Correction:** the control called "no loop" does ask the reader once (it picks place and side from his first reading). So "most of the gain comes from knowing where to soften" was not shown.
**TWO LAST CHECKS, rules before running (51 practice hums, component settings unchanged, `tools/hum_last_checks.py`).** (A) Reader-blind: half-strength softening at EVERY inside note change, always before, and always after. If either comes within 1 point of the component, the new part is "softening at note changes", not the reader in the loop. (B) The same loop with a second reader (his code with half the window): helps if the mean change has its 95% range above 0 and at least 3 notes are helped for each harmed. If not, it is an adapter for one reader and must be called that.
**RESULT OF THE TWO CHECKS (practice data).** (A) Hums: softening every note start without asking the reader 46.8 to 54.8 (+8.0; helped 128, harmed 20), the component 54.4 (+7.6; 123 and 6): difference -0.4 [-1.9, 1.1]. **By the rule, on hums the new part is "softening note starts", not the reader in the loop; the loop only does less harm.** Always before: -0.9. Looked at afterwards, no rule: on the 29 practice singers the loop is clearly better, 42.4 against 35.7 (+6.7 [4.2, 9.2]), because starts are wrong in both directions there; but the final singing test did not pass. (B) Loop with his code at half the window: 51.5 to 52.0 (+0.5 [0.1, 1.0], 8 helped, 0 harmed): holds by the letter, too small to matter. **It is an adapter for one reader with a long window.** The simple version was never run on the final sets and must not be. The +9.6 counts the two men the same (M05 has 9 clips); by clip it is about +6.8. "Right pitch" = the pitch really hummed, measured by our pitch line, not the tune that was meant.
**Open:** do people hear the change (`results/ear_check/index.html`, now with hums); hums heard as singing; GAME as a third reader; wider search before the paper.

### COMPONENT 1 AS A PRODUCT (26 December evening, owner: "at the end I should have a proper component")

**Hums heard as singing: decision before building.** The component no longer decides by kind of voice: humming and singing get the same treatment (version 1.2). Reason: in every test so far the mean change was above 0 for singing too (+10.9 practice, +2.4 [1.2, 3.6] final, about 4 notes helped for 1 harmed), so leaving it out only costs notes. The singing test stays NOT PASSED (its goal was +5) and nothing about it is claimed. The final sets are not run again; for hums heard as singing the only evidence is practice data. Talking is still sent back.
**Checks, rules before running (practice recordings, `bpdr_sts/tools/check_component1.py`):** (1) the clean folder gives exactly the same sound as version 1.0 on the 29 practice singers and the 51 hums; (2) 12 hums and 6 singers in 9 conditions (clean, vacuum, rain, clock, quiet, too loud, telephone, echo, first 5 s): no crash, same length, and in each condition the mean score after is not more than 1 point below the score before; (3) the folder works from another place with only the packages in its list; (4) it runs in its slot of a scratch copy of the shared demo.

**Results (26 December, night). The current component is `component1/`, version 1.2.0; `bpdr_sts/tools/hand_over.py` stays as the declared file of the final tests.** (2) passed: change of the mean over 18 recordings between +8.3 (first 5 s) and +15.1 (rain); clean +10.9; no crash, all lengths right, none sent back. (3) passed: a new Python with only `requirements.txt` gives the same sound (clean, rain, quiet) and all tests pass, after `httpx` was added for the tests. (4) passed: six of the shared demo's own clips went through all six stages in the scratch copy with the demo's own Python. Found and fixed on the way: the connector stopped the demo when a clip was refused (now the original is handed on with the reason) and made the shared page show "96 trees" (now empty). One page run stopped because of a fault in the shared demo on Windows (status file replaced while the page reads it); not ours, noted in `component1/integration/README.md`. The connector is not installed. Practice data only: version 1.2 has no test on new people.

### DOES THE MODEL NEED TRAINING? (26 December, night; owner: "check everything, do we need to improve our model or not")

**Test (`tools/true_notes_limit.py`, practice recordings, a ceiling):** the component's loop steered by the TRUE notes instead of our finder's. If this gains less than 5 points over our notes, also on singers the finder never trained on, the finder is not what limits the hand-over and is not trained again for it.
**Improvement to test instead, rule before running (`tools/better_search.py`), same limits of 18/12 dB and 90/70 ms:** (V1) the loop of 1.2, but a note the reader misses completely is tried with full softening before, then after; (V2) a search: every note is tried at -1, -.5, +.5, +1 while its neighbours are left alone, the best is kept, edits that hurt are taken back. In both, the whole result is kept only if it agrees better with our own notes than version 1.2 does, and notes read too many count against it (F1 with our notes, no true labels). **Choose** between V1 and V2 on group A (hummers F01, F02, F03; singers the finder was trained on). **Confirm once** on group B (hummers M01, F04, F05; singers the finder never trained on): it becomes version 1.3 only if the mean gain over 1.2 is at least 2 points over humming and singing together (each counts half), the 95% range by recording is above 0, neither falls by more than 0.5, at least 3 notes helped for each harmed, and at most 1.3 times as much sound is softened. Afterwards the true-notes test is repeated with the new search.

**True-notes result (80 recordings): the finder is NOT trained again.** Score of the reader with our notes / with true notes: humming 54.4 / 55.2; singing, singers the finder never trained on 41.7 / 43.5. Our own notes score 83.4 and 66.1 there.
**Better search, result.** Chosen on A: V2 (+3.0; V1 +0.6). **Confirm on B: NOT PASSED.** V2 +3.1 [1.8, 4.5], humming +3.1, singing +3.2, softened 1.25 times as much, but 111 notes helped for 41 harmed = 2.7 for 1, and 3 were needed. The rule is not changed.
**Careful version (V3), rule before running (`tools/careful_search.py`):** same search; only notes the reader starts more than a limit away from ours may be edited (limits 30 ms or 50 ms), or 50 ms and the edit must bring the start inside 50 ms. All 80 recordings now count as development: the version with the largest gain among those with at least 3.5 helped per harmed is chosen; if none, version 1.2 stays. **One confirmation on recordings not used for this search:** 11 Vocadito clips and the ends (after 20 s) of 6 longer ones (same singers as before, so new recordings but not new people; both people's labels), and 30 hums drawn at random (seed 0) from training songs of M01, F04, F05 (the finder has seen them; both versions use the same finder). Same pass conditions as above, at least 3 for 1. No further version after it.

**V3 result (80 practice recordings): NO version chosen.** Against 1.2: 30 ms limit +2.5 [1.7, 3.4], 196 helped / 79 harmed = 2.5 for 1; 50 ms +1.4, 1.6 for 1; 50 ms and must land inside +1.0, 1.4 for 1. Needed 3.5. By the rule version 1.2 stays, the fresh recordings were NOT opened, no further version. The gain of the plain search (V2, +3.1 on B) is real on average but it moves more right notes than we allowed, and takes about twice as long.
**True-notes limit with the stronger search V2:** humming 59.9, singing 47.1, against about 57 and 46 with our own notes. Decision unchanged: training the finder again would add about 1 to 3 points to the hand-over.

### WHAT IS LEFT TO IMPROVE (27 December; owner: "we can still improve this, check what we can do")

**Where the mistakes are now (saved practice readings, 1.2, no new run).** Hums / singers new to the finder: F1 54.4 / 41.7; if the reader's EXTRA notes were gone 66.1 / 53.7; if all starts were right 74.9 / 67.7. Most extra notes are one semitone beside the sung note and about 0.12 to 0.14 s long (slides, vibrato). **Also to be said openly:** the time on the right semitone, which matters more for chords than exact starts, hardly changes with 1.2: 85.6 to 86.0 and 74.5 to 75.4.

**Pilot, rule written before running (`tools/steady_and_shape.py`).** The pitch ceiling test closed pitch repair ALONE; pitch steadying TOGETHER with loudness shaping was never tried. Each inside note is held at the nearest semitone (WORLD, a tool by others), then the same loudness loop. The same with true notes is the ceiling. All 80 practice recordings, all used before: this only decides whether the direction is worth building. **Go only if**, with our own notes, the gain over 1.2 is at least 3 points for hums and for singers new to the finder, each 95% range above 0, at least 3 notes helped for each harmed in both, and the time on the right semitone is not lower in either. If it goes: how it sounds must be checked by people, and a test on new people is still needed.

**PILOT RESULT (27 December, 80 practice recordings): NOT PASSED; version 1.2.0 stays.** Steady pitch + loudness, our own notes, against 1.2: hums 54.4 to 64.2 (+9.8 [7.1, 12.5]) but 104 helped / 82 harmed; singers new to the finder 41.7 to 44.0 (+2.3 [-2.7, 7.3]), 76 / 122; all singing +6.5 [2.1, 11.2], 157 / 212. Three conditions failed (gain and range for new singers, harm in both). What did hold: time on the right semitone rose, hums 86.0 to 90.4, new singers 75.4 to 80.1, and the reader now reads about one note for each true note (0.98 / 0.85; before 1.29 / 1.32). Steady pitch without the loudness step is no better or worse than 1.2 (hums -0.8, new singers -11.1): the two must go together. **With true notes:** hums 71.8 (same labels steer and score, so optimistic), new singers 49.5. So for THIS method the finder does matter; "no more training needed" holds only for 1.2. The voice is rebuilt by WORLD and has not been listened to.

### SPEECH-LIKE SINGING (27 December; owner: "this weak point is a problem, find a solution, it can be our novelty")

**Is there a tune left in the voice when someone only speaks the words? (`tools/tune_in_speech.py`, NUS-48E, 12 people who read and sang the same songs, rule written in the script before running.)** Steps between neighbouring vowels, spoken against sung by the same person: same direction 53.3% [51.0, 55.5], step correlation 0.05; the same speech against a wrong song 49.3%, 0.00 (difference 4.0 [1.2, 6.7], 10 needed; correlation .3 needed). Another person singing the same song: 93.0%, 0.84. **NOT recoverable from the voice alone, so no model is trained to guess it.** This is read speech; half-sung singing lies in between and we have no real recordings of it.
**Direction left:** find WHERE in the recording the tune is missing and ask the person to hum only that part; still one sound file is handed over. Proposed to the owner, not built. Known relatives: Guillory et al. 2010 (intended pitch, learned per singer), speech-to-singing with a given melody (AlignSTS 2023).

### TUNE HELPER (27 December; owner: check deeper, find a good user-friendly solution, then code it and let someone use it)

**Research** (four searches, notes in `bpdr_sts/research_notes/`, report in `bpdr_sts/reports/`): VocaRefiner (2013) already puts the pitch of a hum into a sung take, a karaoke patent (CN 103165119 B) finds weak lines, an audiobook patent (US 10,922,484) finds, asks again and inserts. All need a known song or script, or the user finds the place. In our searches we did not find: finding the parts with no clear tune with NO reference and asking for a hum of only those. None of the steps alone may be called new.
**Built apart from Component 1:** `tune_helper/`, port 8528. Version 1.2.0, the demo app and the shared demo are not changed; 1.2.0 stays the version for 31 December.

**Step 1, tune check, rule before running (`tools/tune_check.py`).** NUS-48E: real singing with a really read middle by the same person (same words), and controls with the same cuts all sung or all read. Person and song left out. The cut is set on the training people (at most 5% of 15 s pieces of real tunes asked about). It goes into the page only if (1) at least 90% of the spoken parts are found (half covered), mean by person; (2) at most 10% of the all-sung joins, and at most 10% of the 51 practice hums, get a request; (3) then ONE look at MTG-QBH (real queries, mixed ability, never used by us): at most 10% get a request. The check we already have (ten numbers of `voice_kind`) is trained again the same way; if ours does not separate the windows better, the old numbers are used (in the end all 15 together were used, a change from this rule). This is a sanity check on clear reading against clear singing; it says nothing about half-singing.

**Step 2, joining the hum, rule before running (`tools/tune_join.py`).** The person hears the last 2.5 s before the unclear part, hums them again and goes on; the repeated bit gives place and height. Test with ANOTHER NUS person singing the same song as the second take (other height and speed; no hum data for this exists). Used only if at least 70% of right takes are accepted, of those at least 90% have the height within .7 semitone and at least 80% start within .3 s, and at most 10% of takes from the wrong place of the song are accepted. The hum itself goes into the recording; the words of that part are lost and the length may change (reported as such). Pitch under the spoken words is left for later: nobody has measured such an alignment.

**Step 1 result (development, 12 people, person and song left out): goal of 90% NOT reached, no further change on these people.** First grouping (one cut on 2 s windows): windows right 97.0 (ours) and 98.8 (the ten old numbers), spoken parts found only 58 / 60%. Second grouping (summed evidence): 1 s windows, all 15 numbers: found 79.9% [69.4, 88.2], real singing asked about 6.2%, practice hums 0 of 51, edges typically .29 s off. Our five numbers alone were NOT better than the ten we had. Misses depend on the person (one 33%, two 100%) more than on length (73 to 90%). The three designs were compared on the same 12 people, so 80% is a little flattering.
**Decision:** the page is made as a TRIAL version, because the owner wants people to try it; the person can point at a part the system missed. No claim that the finder is good enough. Frozen: 1 s windows, 15 numbers, summed evidence. The one look at MTG-QBH (first 20 s, at most 10% asked about) follows with this version.
**Step 2 result:** height right 95%, start within .3 s 86% of accepted takes, but the limit of 1 semitone accepted 88% of takes from the wrong place (allowed 10). From the curve on these 60 pairs a limit of .45 is chosen. **Confirmation, rule before running:** 60 OTHER pairs, same four conditions (at least 70% accepted, 90% height, 80% start, at most 10% wrong place).

**The one look at MTG-QBH: NOT PASSED.** 17 of 118 real recordings (14.4%, allowed 10%) got a request, 8 of them for half or more of the recording. Not to be repeated or tuned on. Consequence: the page may only suggest, never refuse, and "This part was fine" is always one press away.

**Step 2 confirmation (limit .45, pairs not used before; only 20 pairs were left of the 80 there are, so 40 joins; same 12 people, and 16 of the 20 are the reverse of a pair used to choose the limit, so this is a weak check): NOT PASSED, narrowly.** Accepted 62% (70 needed), height right 100%, start right 84%, wrong place accepted 11% of 36 (10 allowed). Not to be tuned on these pairs.
**Step 3, page: built** (`tune_helper/`, port 8528, start with `Run-TuneHelper.ps1`). 9 server tests and 1 browser test with a pretend microphone passed; Component 1's 17 tests still pass. A hum that starts .15 s late can already miss the .45 limit (.54), so between .45 and .7 the page still plays the result, says it is not sure, and the person decides (on the first 60 pairs .7 let through 97% of right and 45% of wrong takes). The test results above stay those of .45. Trial version: it only suggests, the person listens and decides. Next: the owner tries it with three recordings (sung, half-spoken, read); usability check only. After that the comparison that decides if this is research: ask nothing / hum the whole tune / hum only the part, on right notes and seconds.

### SUGGESTED TUNES for the unclear part (27 December, decisions from the interview with the owner)

- **Demo is now 15 January 2027** (was 31 December). Owner, 27 Dec.
- Add to the Tune Helper: a model suggests 3 versions for the unclear part, the person picks. The hum stays. Owner, 27 Dec.
- Success = the person likes the version. No claim that it is the tune they had in mind. Owner, 27 Dec.
- Order: hum first, with a button "I can't hum it, give me ideas". Owner, 27 Dec.
- Sound: the person's own voice and words, moved to the new notes. Owner, 27 Dec.
- Start now, not after the demo. Owner, 27 Dec.
- In the 15 January demo only if it is good on 8 January (owner listens that day); otherwise Component 1 1.2.0 alone. Owner, 27 Dec.
- All read, no tune: ask for a hum of the whole tune first, with "I can't hum it, give me ideas" below it; ideas are called new tunes. Replaces the earlier choice "new tune straight away". Owner, 27 Dec.
- Listeners before the demo: the owner and 1-2 friends. Finds problems, is not proof for a paper. Owner, 27 Dec.
- Decided by Claude, 27 Dec: 3 versions that must differ from each other; "3 more" once, then hum or keep; "none of these" is always there and is logged; the first recording can always be brought back; simple guesses (repeat an earlier phrase, move smoothly between the notes) are the rivals, and are used instead if the model is not better; final songs for the test are set apart before training.
- Put off: listening test with 10 or more people (ethics first); search for earlier work on suggestions for half-spoken singing (before any claim that it is new); more than 3 versions.


**Sound test before any training, rule before running (`bpdr_sts/tools/idea_sound.py`).** The read words of a real half-spoken join are moved onto the notes the same person really sang there (best case for any model). Two timings: the spoken pace stretched towards the pace of the singing around it (at most 1.6 times, the vowels take the stretch), and the real sung timing. Go on only if (1) the next reader hears the intended semitone for at least 80% of the vowel time, mean by person, and (2) the owner would accept at least 4 of 6 clips in their own recording. If not: fix the sound or go back to the owner; do not train a tune model.
Scope: the output stays one WAV; notes used inside are not handed on. The model must later be scored on the mean of its 3 versions, never the best of 3, against simple guesses and equally varied random tunes in the key.

**Sound test, part 1 PASSED:** right semitone for 98.7% of the vowel time with the stretched spoken pace, 98.0% with the real sung timing (target 80; real singing itself 79.9%). 11 of 12 people; the 12th (ZHIY) gave no result before the time limit, twice, cause not found. Best case: notes, words and phone times were known. Part 2 waits for the owner: `bpdr_sts/results/idea_sound/listen.html` (6 people, versions A and B in random order, key in `listen_key.json`; the rule counts the stretched-pace version, because only that one is possible without knowing the real timing).

**Sound test, part 2 NOT PASSED (owner, 27 Dec):** stretched spoken pace accepted 1 of 6 (4 needed), real sung timing 5 of 6. Same voice tool in both, so the rhythm is the main problem, not the voice.
**Second sound test, rule before running:** the rhythm now comes from the singing around the gap: the usual time between notes in the 4 s before and after (heard by Component 1's own note finder) is one step; every syllable gets one step, a syllable spoken clearly longer than usual and the last one get two. Other songs than in the first test, 6 people, against the real sung timing, random order, owner answers. Go on to the tunes if at least 4 of 6 are accepted. If not, the rhythm must come from the person (tap or hum), and no tune model is trained.

**Second sound test, reader part:** intended semitone 96.6% with the new rhythm, 95.1% with the real one (12 people). Waits for the owner: `bpdr_sts/results/idea_sound2/listen.html`. Seen while running: WORLD sometimes takes 50 s for a 3 s piece in the worker processes; must be solved before it goes in a page.

**Owner's trial, 27 December (two recordings on the page): NOT GOOD ENOUGH.** Owner read a text like speech; the page asked for a whole hum and then used ONLY the hum, words lost, and the result sounded like the input. Owner: the user must hear a considerable improvement of their own input.
**Change:** (1) read words + a hum of the whole tune = the words sung on the hummed tune and rhythm (rhythm from the person, which the first sound test asked for: real rhythm accepted 5 of 6, spoken rhythm 1 of 6); (2) a sung recording gets a version with steadier notes, tidier timing and even loudness; the person picks, the plain recording is always one of the choices. `tune_helper/better.py`, older `bpdr_sts` code used unchanged. These steps are known work (speech-to-singing from a template, pitch correction), not a novelty. On the owner's own recording 23 syllables were put on 12 hummed notes. Not measured yet: whether people prefer it, and whether a better sung version is read better by the next part.

**Owner, 27 Dec, after hearing "words on your tune":** words not clear, voice not robotic, the tidier tune is better. Improve it without help; automate everything.
**Clear words, rule before running (`bpdr_sts/tools/clear_words.py`).** Automatic judge: Whisper base.en (others' model, only for testing, not in the app) writes down the spoken clip and the sung result; score = share of the spoken words found again in order. Read clips of NUS-48E, the tune from ANOTHER person's real singing of the song. Ways: the sound we have, and three new ways (`clear.py`: world, mix, psola). Chosen on 6 people; then one look at the other 6: use the best one only if at least 10 points more words are found than now and the next reader hears the wanted semitone at most 3 points less. The tidier tune ("song") becomes the first choice on the page.

**Clear words, first result:** with a tune that has as many notes as the words, the sound we have keeps 87.8% of the words; the three new ways 82.4, 85.4, 76.3: not better, not used. On the owner's own two recordings nearly all words are lost: 23 syllables on 12 hummed notes, about .23 s each.
**Second test, rule before running:** same judge, but the tune is ANOTHER song (8 s), so notes and words do not match, as with the owner. New: every syllable gets at least 1.0 or 1.25 times its spoken time, the notes after it move back (at most 20 s in all). Chosen on 6 people, one look at the other 6; into the page only if at least 10 points more words are found than now, and the next reader hears the wanted semitone at most 3 points less.

**Second result: NOT PASSED** (85.0 against 79.4%, 10 points needed). The songs are famous, so the judge may guess the words: a weak test. On the owner's recordings step by step: taking the voice apart costs almost nothing; moving it 5 semitones up costs most (47 to 5%, 79 to 58%); the tune costs the rest.
**Third test, rule before running (`tools/clear_words2.py`):** ordinary sentences with known text (LibriSpeech dev-clean-2, CC BY 4.0) sung on REAL hums (HumTrans practice singers), one sentence and one hum per person. New: the middle of the tune sits 0 to 3 semitones above the speaking voice instead of 3 to 5 with whole octaves only; the tune keeps its shape. Together with the pace and the "mix" sound. Chosen on 12 people, one look at 12 others: into the page only if at least 10 points more of the true words are found than now and the wanted semitone is heard at most 3 points less. Then the owner's own recordings as a last check.

**Third test: NOT PASSED.** 12 people, ordinary sentences on real hums: spoken 96.7% of the true words, page now 79.0, lower tune 76.5 to 79.2, "mix" 71.8. The height is NOT the cause (the claim from the owner's two recordings was wrong). One step at a time: taken apart 96.8, cut into syllables 90.9, tune height at spoken timing 90.2, tune timing 76 to 83. Only 226 of about 317 syllables are found.
**Syllable finder, rule before running (`tools/train_syllables.py`):** a small network marks where every vowel starts and how long it lasts, trained on the phone times of the NUS-48E READ recordings (10 people, 2 for checking). Judge: the same 12 choosing sentences, then ONE look at the 12 other people. Into the page only if on the other 12 at least 10 points more true words are found than with the page as it is now, and the wanted semitone at most 3 points less.

**Syllable finder:** on the 2 people kept aside it finds 91.1% of the vowels within 50 ms, the way we have 59.7%. But the words are NOT clearer: 77.0 to 78.9% against 79.0 on the 12 choosing people. Not used; the 12 other people were not opened.
**Last try for clear words, rule before running:** the note starts move halfway or fully towards the speaking rhythm. Same 12 people, then one look at the 12 others; same limits (10 points, 3 points). Also measured: how many words the judge finds in REAL singing of the same words (NUS-48E), because that is the most any version can reach. If this fails, no more tries with this judge.

**Clear words, last try PASSED.** Choosing people: 90.1% against 79.0 (halfway rhythm 81 to 82). The one look at 12 OTHER people: **94.1% against 82.2%** of the true words (+11.9, 10 needed), wanted semitone 100.0 against 99.8; spoken 98.2. Owner's two recordings: 5 to 42% and 32 to 47% (spoken 47 and 79). Real singing of NUS phrases: 94.3 (other sentences). The version = trained syllable finder + the rhythm the words were spoken in, slowed evenly to the length of the tune + the tidied notes. In the page as "Your words, extra clear"; the hum's rhythm stays as "more like a song". Limits: judged by a speech program, not by people; the 12 other people are now used up; the rhythm is not the hummed one, and the owner accepted a similar rhythm only 1 of 6 times between real singing, so the owner's ears decide. Five versions were tried on the choosing people before this one.

**Tune model, rule before training (`tools/train_ideas.py`).** One small model fills in missing notes when the rhythm and the notes on both sides are known; with nothing known it writes a whole tune (all-read case). Trained on POP909 and Nottingham (songs split first, 10% never seen). Check 1 (sanity): on unseen songs it must predict the hidden notes better (bits per note) than a two-note table made from the same training songs. Check 2 decides: a blind listening page, the owner's voice, model tunes against rule tunes (`song_maker.new_tune`), random order; the model goes into the page only if it is chosen in more than half of the pairs, otherwise the rule tunes are used. The mean of all versions counts, never the best of 3. One training run. Known kind of model (melody infilling); not a novelty.

**Tune model, check 1 PASSED:** 453,768 numbers, 13,243 pieces to learn from, 1,726 pieces of 205 songs never seen. Hidden notes in a gap 2.19 bits (two-note table 2.69), next note right 47% against 32%; whole tune 2.27 against 2.68. After training only the last note was changed by hand (home note without a big jump). **Check 2 waits for the owner:** `bpdr_sts/results/ideas/listen.html`, 8 blind pairs, the owner's two read recordings, model against rule tunes, versions not picked by ear; the model needs more than 4 of 8 ("same" does not count for it).

### DO THE TUNE HELPER VERSIONS KEEP THE TRUE TUNE? (27 December, GOAL check 3; rule before running)
Practice hums of HumTrans with their true notes (the 50 of `reader_loop/hums`, first 10 s), words from LibriSpeech, every version read by the unchanged reader of the next component. Compared: raw hum, 1.2.0, "extra clear", "more like a song", the hum made better. Two scores, the same freedom for all (any key, one speed between 0.5 and 2 times, one start): **tune** = same notes in the same order, repeated notes joined; **tune and rhythm** = right note within 50 ms of the true time. A version does no harm if its mean is at most 3 points under 1.2.0. If "extra clear" harms the rhythm and "more like a song" does not, "more like a song" becomes the first choice. If all harm, the page hands on the hum through 1.2.0 for the notes and the sung words are only for listening. One run.

### A SECOND FIXED READER (27 December, GOAL check 2; rule before running)
Reader: Basic Pitch 0.4.0 of Spotify (Apache-2.0, others' work, its public model and its default settings), made one note at a time by keeping the louder of two notes that overlap. Same 80 practice recordings (51 hums, 29 sung), same finder notes, the 1.2 loop and all its settings unchanged, only the reader it asks is different. Score: right note and start within 50 ms, by person. **Passed if the mean gain over the raw recording is above 0 with the 95% range above 0, for hums and for singing separately, and at least 3 notes are helped for each harmed.** Also shown: the recording shaped for the OTHER reader (does it carry over?). One run; practice data, so even a pass is not a final proof.

**Second reader, result: PASSED by the letter of the rule, but too small to matter.** Basic Pitch asking itself: hums 59.5 to 60.3 (+0.7 by person [0.2, 1.3], helped 11, harmed 0); singing 48.6 to 49.2 (+0.6 [0.1, 1.2], helped 24, harmed 7). The next component's reader with 1.2 on the same files: +10.3 and +10.9. A recording shaped for Basic Pitch gives the other reader almost nothing (+0.1, +0.3). Also: Basic Pitch on the raw recording (59.5, 48.6) is better than the fixed reader after our help (54.4, 42.4). **So 1.2 is an adapter for one long-window reader; the paper must say this and may not claim that the method works for readers in general.** The rule should have asked for a useful size (for example 3 points); noted for next time.

### SYLLABLE FINDER THAT MAY BE RELEASED (27 December, GOAL check 6; rule before training)
The present one learned from NUS-48E, which is for research only. New one: same network and same training steps, learned from LibriSpeech train-clean-5 (CC BY 4.0) with the [LibriSpeech Alignments](https://zenodo.org/records/2619474) (CC BY 4.0, sound times made by a program, not by people). 8 people are kept out: 3 to choose the cut, 5 for the check. **It replaces the present one if, on the 5 people, its F1 for vowel starts within 50 ms is at most 2 points under the present one, and the words found by the speech program on 10 sentences of these 5 people sung on hums are at most 3 points under the present one.** One training run.

**True tune, result (51 practice hums, 6 people):** the notes in order are kept by all (1.2.0 79.1; extra clear 78.4, more like a song 77.6, singing made better 79.2; all within 3 points). The rhythm is not: right note at the right time 58.5 for 1.2.0, **30.0 for extra clear (-28.5 [-32.2, -24.7]), 46.8 for more like a song (-11.7 [-15.4, -8.0])**, 58.6 for the singing made better (+0.1 [-3.0, 3.3], no harm). By the rule the page now hands on the hum itself through 1.2.0 (`accepted.wav`) and gives the sung words as a separate file (`voice.wav`) for listening. Cost: harmonies made from the hum will not lie exactly under the sung words. Earlier "99 to 100% right semitone" only meant that the reader hears the notes we made. For the paper: words and rhythm pull against each other (clear words 94% with the rhythm at 30; 82% with the rhythm at 47).

### WHY DOES IT HELP ONE READER AND NOT ANOTHER? (27 December; rule before running, `tools/window_study.py`)
Guess: the method repairs the blur that a long listening window puts on note starts, so its gain should grow with the window. Same 80 practice recordings, same finder notes, the 1.2 loop unchanged; the next component's own code (read only) with four windows: 1024, 2048, 4096 (the real one) and 8192 samples. Score: right note, start within 50 ms, by person. **The guess holds if the gain at 4096 is larger than at 2048, and at 8192 larger than at 2048, each with the 95% range above 0, for hums and singing separately.** Second question, a check BEFORE using the method, without true notes: does the share of our finder's notes that a reader starts 30 to 250 ms off, on the raw recording, put the five readers (four windows and Basic Pitch) in the same order as their gain? Reported as it is; five readers are too few for a proof. If the guess fails, the paper only describes one reader. One run, no change of the method afterwards. (The windows at 2048 and 4096 have been looked at before with other settings: at 2048 without a loop of its own there was no gain.)

**Window study, result: THE GUESS HOLDS (practice data).** Gain of the unchanged loop by person, hums / singing: window 1024 0.0 / +0.2; 2048 +0.5 / +1.3; **4096 +10.4 / +10.9; 8192 +11.5 / +7.3**; Basic Pitch +0.7 / +0.6. Gain at 4096 minus 2048: +9.9 [4.7, 16.8] and +9.7 [7.4, 11.9]; 8192 minus 2048: +11.0 [8.7, 13.7] and +6.0 [4.0, 8.1]. It does not simply grow with the window: 8192 minus 4096 is +1.1 [-6.5, 7.4] and -3.6 [-6.4, -0.7], and 8192 stays the worst reader even with help (40.4, 25.8). Check without true notes (share of our finder's notes the reader starts 30 to 250 ms off): 24 to 44% for the three or four readers with no useful gain, 51 to 61% for the two with a large gain; it separates the two groups here, but only five readers, one of them another program, and the same finder steers the edits. **What the paper can say: the method repairs the time blur of long-window readers and does nothing for short-window ones; a simple check without labels hints which kind a reader is.** A shorter window (51.5 / 46.5 untouched) stays the better choice whenever the reader can be changed.

### DOES IT REPEAT ON RECORDINGS NOT OPENED BEFORE? (27 December; rule before opening, `tools/fresh_study.py`)
The set kept back in `careful_search.py`: 17 Vocadito parts and 30 HumTrans hums, never scored. Component 1.2.0 frozen. **New recordings, not new people, and the finder learned from the hums and from part of the Vocadito recordings, so this only checks that the results are not an accident of the 80 practice recordings; it is not a final test.** Repeats if (a) the gain of 1.2 for the real reader is at least 5 points with the 95% range over recordings above 0, for hums and for singing; (b) the gain at 4096 minus the gain at 2048 is above 0 with its 95% range, for both. Basic Pitch is shown too. One look; the set is then spent.

**CORRECTION (27 December, same day): the singing half was NOT unopened.** 11 of the 17 parts (the first 20 s of tracks 3, 8, 9, 16, 17, 28, 31, 36, 38, 39, 40) had been scored on 26 December with the first four-round version. Only 6 parts (20 to 40 s of tracks whose first 20 s were used) had never been scored: 29.9 to 36.5, +6.6 [2.5, 11.0]; the 11: +11.9 [9.0, 15.6]. The 30 hums had not been used for this method, but the finder learned from them. The words 'never scored' below hold only for the 30 hums and 6 sung parts.
**Fresh recordings, result: REPEATED, both (a) and (b).** 1.2.0 frozen, real reader: hums 50.7 to 59.0 (+8.3 [6.0, 10.6], helped 81, harmed 1), singing 29.5 to 39.5 (+10.1 [7.3, 13.1], helped 200, harmed 32). Gain at 4096 minus 2048: +8.2 [5.8, 10.4] and +9.2 [6.4, 12.3]. 2048: +0.2 and +0.9; Basic Pitch +1.1 and +1.4. None refused. New recordings, not new people. The set is now spent.

**Open syllable finder, result: PASSED, now in the Tune Helper.** 28 people, 20 to learn from, 3 to choose the cut, 5 for the check. Vowel starts within 50 ms on the 5: F1 94.4 (old one 90.4); words found in 10 sung sentences 88.9% (old one 86.3%). The 94.1% of the earlier test belongs to the old finder; 10 sentences are few and the times were made by a program that knows this kind of speech, so read this as "not worse". The old weights are kept in `results/syllables_open/syllables_nus_old.npz`.
**All tests on the new Tune Helper:** 13 server, 3 browser and 17 Component 1 tests pass (two browser tests timed out once while everything ran together, and passed when run alone).

**What the windows get wrong (saved practice outputs, `tools/fresh_split.py`):** right pitch but start 50 to 250 ms off, before and after: hums 2048 28.1 to 27.5%, 4096 34.7 to 25.5%, 8192 44.1 to 33.1%; singing 2048 30.4 to 28.9%, 4096 46.4 to 33.7%, 8192 51.5 to 44.2%. So short windows ALSO start many notes wrongly, and the method does not repair those. "Time blur" is therefore only part of the story. Also: the gains at 4096, and the 2048 loop on hums (+0.5), were known before the window rule was written; new were 1024, 8192, the 2048 loop on singing and Basic Pitch.
**Control, rule before running (`tools/scaled_edits.py`):** maybe short windows gain little only because the edits (90 ms before, 70 ms after) were made for 4096. Edit lengths scaled with the window (1024: a quarter, 2048: half, 8192: double), all else unchanged, same 80 practice recordings. The window explanation stays if the gain at 4096 is still larger than the gain at 2048 with fitted edits, 95% range above 0, for hums and singing. If not, the paper says that the edits only fit 4096. 1.2.0 does not change whatever comes out.

**Control, result: the window explanation STAYS (practice data).** Fitted edits, gain on hums / singing: 1024 +0.1 / +0.3; 2048 +0.4 / +1.2; **8192 +18.3 [13.9, 23.7] / +11.7 [9.1, 14.5] (with the 4096 edits +11.5 / +7.3)**. Gain at 4096 minus 2048 with fitted edits: +10.0 [5.2, 16.8] and +9.8 [7.6, 12.0]. So short windows gain little also with fitted edits, and the right edit length grows with the window. Not yet in the paper.

**Self-fitting to any reader (27 December, owner: "use any method that works better"). `tools/self_fit.py`.** Aim: the weakness BERT-APC names (later steps depend on right note edges), solved at the reader's input and without setting anything by hand. BPDR is not used. The component plays three made-up tunes with known note times to an unknown reader, tries edit lengths of 0.25 to 3 times today's, and keeps one, or switches off.
*Built with the known readers only:* first tones were too easy (4096: 100% right before), so notes were made shorter and uneven in loudness. Then test notes right before / best: 1024 92/92, 2048 95/95, 4096 82/95, 8192 21/64.
*Locked choice:* off when the best length gains under 5 points on the test notes; otherwise the middle one (the longer of two) of the lengths within 3 points of the best. This gives off, off, 1.5, 1.5 (first written here as 1.0 for 4096, a slip of mine, corrected before any recording was scored; the rule itself did not change). New readers by the tones alone: pYIN 3072, 6144 and YIN 4096 on with 1.5; both Praat readers off.
*Test, one look, rule before running:* new readers pYIN 3072 and 6144 (same program), YIN 4096 and Praat with a pitch floor of 16 Hz (other programs, long windows), Praat floor 75 (short). Same 80 practice recordings, so this is development evidence. It PASSES when, for hums and for singing: (a) every new reader that is switched on gains, 95% range by person above 0; (b) at least one switched-on reader is not pYIN; (c) at pYIN 6144 self-fitted edits beat today's fixed edits, range above 0; (d) on no switched-on reader are they more than 1 point below the fixed edits; (e) on readers switched off, today's edits would have gained under 2 points. Also reported, no rule: softening after every note change with the fitted length and half depth without asking the reader (blind), and notes wrongly split or joined (Molina et al. 2014) before and after. If it fails, 1.2.0 and the window study stay the contribution. 1.2.0 stays frozen for the demo in any case.

**Self-fitting, result: DID NOT PASS (one look, stop here).** (a) yes, (b) yes (YIN), (c) NO: at 6144 fitted minus fixed +0.7 [-0.2, 1.5] hums, +1.2 [-0.6, 3.0] singing; (d) NO: 3072 hums -1.3, YIN singing -1.8; (e) NO: Praat 16 Hz was switched off, but today's edits gain +3.2 there on singing. Choosing the length from made-up tones is not better than today's fixed lengths. No second version.
*Seen in the same run (reported, not a pass rule):* today's fixed 1.2.0 edits, gain hums / singing: pYIN 3072 +4.6 [1.7, 9.1] / +5.0 [3.5, 6.7]; pYIN 6144 +15.0 [10.8, 18.9] / +11.4 [10.0, 12.9]; **YIN 4096 +3.0 [1.7, 4.4] / +9.4 [7.0, 11.8]; Praat 16 Hz +1.9 [0.8, 2.8] / +3.2 [2.0, 4.4]**; Praat 75 Hz (short) +0.2 / +0.2. So the help is not limited to one pitch program (the note grouping code was the same for all). Asking the reader against blind softening (fitted length): singing +5.0, +7.9, +7.6, all ranges above 0; hums +0.8, +5.0, -0.9.
*Split and joined notes:* practically unchanged everywhere (changes of 0 to 2 points). The method corrects start times, NOT wrong splits or joins. The gap named in the proposal stays open.

**FINAL COMPONENT 1, method 2.0 (27 December, decisions in `DECISIONS.md`).** Owner: the handed-over copy may have its pitch steadied, only on notes our model is sure about.
*Trap checked first (`tools/steady_check.py`):* the hum labels take their pitch from the same tracker as our notes. Scored with the WRITTEN score instead (one shift per recording) the earlier pilot still gains over 1.2: hums 41.5 to 49.5, by person +9.4 [6.3, 13.7]; new singers with human labels +2.3 [-2.9, 7.1]. **Notes split by the reader: hums 17 to 4%, singing 29 to 4%.** Joined: hums 20 to 23%, singing 19 to 30% (worse).
*Why notes were harmed:* mostly not our note model. The reader starts a steadied note 50 to 130 ms early after a gap, and repeated notes of one pitch melt together.
*Design (`tools/sure_notes.py`):* hold the pitch later when the reader starts early; a 70 ms dip of 1 semitone before a repeated note. Designed on every second practice recording, checked once on the others. Then a gate for unsure notes, then a test on hums never used in any test, each with a note model that never heard that person.
*Design result (24 clips of 10 s, half 0):* muting the first moment of a note the reader starts early, plus a 110 ms dip of 2 semitones before a repeated note: reader hears true notes hums 41.2 to 48.2, singing 39.1 to 54.8 (six constructions compared, this one LOCKED: "quiet, dip .11 of 2").
*Check of the locked sound on the other half (40 practice recordings, all notes steadied, no gate yet), against 1.2.0:* hums, written score 46.7 to 59.5, by person +13.6 [9.8, 17.8], helped 62 harmed 23, split 19 to 3%, joined 15 to 17%; singing 43.6 to 58.8, +15.2 [9.6, 21.4], 115 / 76, split 28 to 8%, joined 18 to 19%; new singers (only 5) 47.8 to 57.2, +9.3 [2.5, 16.0], 36 / 30. These recordings were used for other studies before: development evidence, not proof. Harm is still above the rule, so the gate is needed.
*Gate:* a trained gate (person left out) was not better than one plain rule, so the plain rule is used: steady a note only if the reader, after 1.2.0, does not hear it at our time, pitch and in one piece, and our pitch is at least .05 semitone from the border. Everything else keeps the person's own samples; edits that do not work, or spoil a neighbour, are taken back.
*Trial of the whole 2.0 (`tools/version2.py`, development recordings), against 1.2.0:* 40 gate hums (note model never heard the person) 51.2 to 60.6, by person +9.4 [6.1, 13.1], helped 63 harmed 5, split 16 to 7%, 13% of notes steadied; all 29 singers 41.5 to 53.7, +12.2 [9.7, 14.7], 166 / 51; 15 singers new to the finder 41.7 to 52.0, +10.2 [6.6, 14.1], 86 / 33, split 25 to 13%, joined 25 to 26%.
*LOCKED before the test* (sha256 start: version2.py 8843d56fdd252ed9, sure_gate.py 8a37849613ae7342, sure_design.py 288f6984fceae9e0). Test = the 120 hums of the `test` list, first 10 s, 6 people, one leave-one-person-out note model each. The person is new to that model; the SONG may not be, and the song is not used by the method. The new-singer condition of the rule is judged on the trial above (practice recordings), so only the hum half is a test on unused recordings.
*Rule for that test, against 1.2.0:* hums, written score: at least +3, range by person above 0, at least 3 helped for each harmed, fewer split notes, joined not more than 1 point up; singers new to the finder: at most 1 point worse and helped at least equal to harmed. One attempt. If it fails, 1.2.0 is the final method.

**2.0, TEST RESULT (27 December, run once, files as locked): PASSED.** 120 hums no earlier method test used, 6 people, each with a note model that never heard the person; written score. Right notes: untouched 47.2, 1.2.0 53.2, **2.0 62.3; against 1.2.0 by person +9.1 [7.5, 10.9]**; helped 190, harmed 19; split 15 to 6%; joined 20 to 19%; 13% of notes steadied. Every person up (F01 50.6 to 61.6, F02 46.7 to 54.3, F03 71.0 to 77.3, F04 53.0 to 62.5, F05 55.5 to 63.4, M01 42.3 to 54.7). Our own notes 80.1. Limits: 6 trained-data people from one data set, songs may be known to the note model, one shift per recording chosen from the labels, first 10 s, single note models and not the three of the product; singing only on practice recordings. This set is now SPENT.

**2.1, softer cuts (owner listened to 2.0 on 27 December: tune fine, but "in some parts the cutting is not smooth").** `component1_v2/component1/smooth.py`: all loudness changes faded over 50 ms, edits that did not get a note heard are dropped, every other edit is halved up to three times while the reader still hears the note. *Rule before running (`tools/version21.py`):* on 40 other gate hums and 29 singers (development), 2.1 may lose at most 1 point by person against 2.0 in each group, and the time with a cut deeper than 6 dB must fall by at least half. If it holds, one test on 120 NEW unused hums (seed 6, none of the 240 before): at least +3 over 1.2.0 with range above 0, 3 helped for each harmed, at most 1 point under 2.0. Then the owner listens again.

**2.1, first version: FAILED its rule** (`results/version21`): deep cuts fell a lot (over 6 dB: hums 5.8 to 1.1% of the time, singing 12.8 to 6.9%) but 2.1 minus 2.0 was -1.5 [-2.1, -1.0] on hums and -3.8 [-5.2, -2.6] on singing. It protected only notes our own model has. *Second and last version (`results/version21b`), same rule, same recordings:* an edit is made softer only where the reader's whole reading stays the same (start within 13 ms, same pitch, nothing new or gone).

**2.1, second version: FAILED its rule too, stop.** Score kept (2.1 minus 2.0: hums -0.2 [-0.6, 0.0], singing -0.9 [-1.9, -0.2]), but time with a cut over 6 dB fell only from 5.8 to 3.9% (hums) and 12.8 to 11.1% (singing); half was asked. The `test2` list (117 hums) was never opened and stays unused. *Decision:* the fixed reader needs cuts that people dislike, so there are two sounds: `accepted.wav` (2.0, unchanged, the only file handed on) and `listen.wav` for the person: the same steadied notes, no change of loudness, no dips. `listen.wav` is not a result and is not scored. Code of the smoothing kept in `archive_smooth_2026-12-27`.

**One page for everybody (27 December), `component1_v2/voice_page`, port 8530.** The Tune Helper's steps on 2.0. What the person picks never changes `accepted.wav`. New "clearly in tune" sound for listening: all sure notes, same length and timing. Measured on the 8 listening examples, not a result about people: notes off pitch (median) 5 to 24 cents before, 1 to 7 after; delay 0 ms; no new clicks; no holes in the loudness (in example 2 whole loud notes are turned down). Next: owner's ears, then the paper around 2.0.

**Noise removal for what people hear (27 December, owner: "recorded voice is not clear, noise and background sounds").** Seen first: our "clearly in tune" sound made noise 5 to 8 dB louder against the voice. Tool by others: DPDFNet (Ceva, Apache-2.0). Listening sounds only; `accepted.wav` stays 2.0 on the raw take.
*Rule, before running (`tools/noise_check.py`):* two models (2 and 8, 48 kHz), each with no limit and a 12 dB limit; 6 development hums, 6 development singers; clean, vacuum, rain, clock at 10 dB. A setting may be used if (1) on clean takes at most 1% of the time inside notes loses more than 6 dB and the median pitch change is at most 5 cents; (2) with vacuum and rain, noise in the gaps falls by at least 8 dB on average, and at most 3% of the time inside notes loses more than 6 dB against the clean take; (3) delay 0 within 1 ms; (4) at most 5 s for 10 s of sound. Among those that pass, the one with the least noise left; if none passes, a plain spectral filter or nothing. An engineering check, not a result for the paper.
*Result: both DPDFNet models FAILED and are not used.* On the first 4 hums (the run was stopped, the rule could no longer be met) clean hums lost more than 6 dB in 24 to 48% of the time, up to 99% in one hum: a speech cleaner takes a steady hum for noise. **Used instead: a plain spectral filter, `component1_v2/component1/clean.py`** (noise learned from the gaps between notes, plus what is always there at one frequency; at most 20 dB down; goes back if the voice gets thinner). It was adjusted three times on these same 12 recordings. Last run: voice lost in clean, vacuum, rain, clock at most 0.1, 0.0, 0.1, 0.7% of the time; gaps quieter 8.8, **4.2 (vacuum, weak)**, 13.7, 13.7 dB; 0.15 s. Vacuum and rain together 9 dB, so the rule holds, but not for the vacuum alone.
*Also fixed:* "clearly in tune" no longer lifts the noise between notes (4 examples: at most 4 dB over the recording, before 4 to 6). *Found on the owner's own try:* the syllable finder took three background sounds before the first word for syllables and sang them; from the cleaned voice it does not. `accepted.wav` is byte for byte the same (2 recordings).

**Is a better note model worth training for 2.0? (27 December, owner asked for the best model.)** With 1.2.0 perfect notes gained under 2 points, so it was not trained again. 2.0 leans more on our notes. *Rule before running (`tools/ceiling2.py`, every second development recording of `version2`):* the locked method steered by the TRUE notes. If that is at least 5 points above 2.0 with our notes for hums or for singers new to the finder, a better note model is trained; if not, the fixed reader is the limit and nothing is trained. A ceiling, not a result.

*Where the note model is wrong (`tools/finder_errors.py`, 120 gate hums, person left out):* starts 95.2 right within 50 ms, but only 83.9% of the found notes have the right semitone. Starts are not trained again.

**NOTE CHOOSER, for 2.2 (27 December, written before training; `tools/chooser.py`).** A small Transformer reads all notes of a recording at once (how far each is from a semitone, how it moves, its length, and the intervals between all pairs) and says which semitone was meant: 2 lower to 2 higher than plain rounding. The answer cannot depend on the key: only intervals go in. Learned from HumTrans hums with their written tunes. Known kind of model (BERT-APC and others choose intended notes with a Transformer): NOT a novelty. Arms: (A) real hums only, (B) first the melodies of POP909 with made-up pitch errors, then real hums (made-up errors are for learning only, never for proof). Each person left out in turn, and every song this person is tested on left out too.
*Fixed before any training (second opinion):* the `test2` hums are kept out of all training for Go 1 and Go 2 (the first program would have used them); the answer is asked and scored on the first 10 s only, as in the real method; each person's cut is chosen on the other five people; 3 runs averaged. *Expected:* 3 to 5 points, not 18: an older Transformer with all labels gave 87.0 against 82.0.
*Ceiling result:* true notes against our notes in 2.0: hums +18.5 [11.6, 26.3], new singers +16.6 [9.8, 23.1]. Passed. How much of it is the semitone alone: `tools/ceiling_pitch.py`.
*Go 1 (120 gate hums):* right semitone at least 3 points above rounding, range by person above 0. The better arm is taken; the chance from which a note is changed is chosen on the training people.
*Go 2 (the whole method, 40 gate hums and 29 singers of `version2`, against 2.0):* hums at least +2 by person with range above 0 and at least 2 helped for each harmed; singers at most 1 point worse.
*Then one test* on the unopened `test2` hums, against 2.0: at least +2, range by person above 0, at least 2 helped for each harmed. If it fails, 2.0 stays.

*Semitone alone (our starts, true semitone, `tools/ceiling_pitch.py`):* hums +15.8 [9.4, 22.6] of the 18.5, all singing +7.1 [3.8, 10.9], new singers +10.1 [5.0, 15.4].
*Go 1 result: PASSED.* 120 gate hums, person and song left out, `test2` kept out, 3 runs averaged, 1,000 steps (fixed from the training loss after one trial): rounding 83.8, arm A 91.4 (+7.6 [4.1, 11.8], 199 notes helped, 22 harmed, better for 6 of 6 people), arm B 91.0 (+7.2 [4.1, 11.0]). Learning first from made-up mistakes did not help. Arm A is taken; best cut for all: change whenever another semitone is the most likely.
*Go 2 result (`tools/version22.py`, folder `results/version22`): NOT PASSED as written.* Hums passed: 60.6 to 66.7, by person +6.2 [3.1, 9.9], 59 helped, 10 harmed, better for 6 of 6 people. Singing failed: 53.7 to 45.6, by person -8.1 [-10.5, -5.6], 58 helped, 175 harmed (new singers -6.9). The chooser learned only from hums; it moved 30% of the notes in singing and 11% in hums. `test2` stays closed. (`results/version21` and `tools/version21.py` belong to the old failed smoothing; for a few minutes they were mixed up with this test, found before any score was read, restored from the session log.)

**2.3 = 2.0 plus the chooser only for humming (27 December; this routing was added AFTER seeing Go 2; rule before scoring).** The chooser is used when "humming" is the most likely answer of the recogniser for the whole recording; no threshold is searched. Hums: recogniser trained without that person (`train_voice_kind.py` recipe). Singers: the recogniser in use (it never learned from Vocadito). Same bars as Go 2: hums at least +2 by person, range above 0, 2 helped for each harmed; singers at most 1 point worse. One routing version only; if it misses, 2.0 stays. If it passes: 18 models (arm A, 1,000 steps, cut 0), then `test2` once with the bars written above. `test2` has only hums: it says nothing about singing.
*2.3 on the practice recordings: PASSED.* Hums 60.6 to 64.3, by person +3.7 [1.9, 5.5], 38 helped, 9 harmed; 28 of 40 hums were called humming. Singers 53.7 to 53.3, -0.4 [-1.2, 0.0], 1 of 29 called humming; new singers unchanged. The harm of the chooser in singing is not one shift of the whole recording (best shift gives the same 57.8 against 71.0).
*LOCKED for the one test on `test2` (117 hums), before training its 18 models and before any of these hums was run:* the column `routed` decides: at least +2 by person against 2.0, range above 0, at least 2 helped for each harmed. Chooser on every hum is information only. Files: {'tools/chooser.py': 'd6432e5bd0c1', 'tools/version2.py': '8843d56fdd25', 'tools/version22.py': '17ed86b592d8', 'tools/version23.py': 'cceb64205761', 'tools/sure_gate.py': '8a37849613ae'}.
*Paused (27 December, late evening):* low memory stopped the training of the test models after 5 of 18, then the battery was at 9%. No `test2` hum has been run or read. It continues from the saved models, nothing in the lock changes.
**2.3 TEST RESULT (`test2`, 117 hums, one run, one look, 27 December; locked files unchanged): PASSED.** Untouched 48.7, 1.2.0 55.0, 2.0 63.2, **2.3 67.9**; against 2.0 by person +4.7 [2.7, 6.9], 136 helped, 25 harmed, better for 6 of 6 people. 92 of 117 called humming. Information only: chooser on every hum 69.1. `test2` is SPENT. *Limits:* the six people are the ones used all through development (left out of each model, but not new to the project); one dataset of hums; the humming recogniser learned from that dataset, so real users' hums may be recognised less often; nothing new shown for singing (practice 53.7 to 53.3). Score saved in `bpdr_sts/results/version23_test2_score.txt`.
*Built in as Component 1 2.3.0:* the same code gives the same notes as the training program on 25 of 25 hums; on 12 practice hums through the real `prepare()` all were called humming, nothing failed, no time added that could be noticed (8 to 14 s for 10 s); the owner's own hum gives the same file as 2.0 (no note changed).
*Words sung on a hum use the same notes (`tools/check_words_path.py`, 112 already used hums with changed notes):* right notes in "more like a song" 91.5 to 93.5 (+1.8 [1.0, 2.5]), in "extra clear" also not harmed (tidied tune 90.8 to 93.5). Nobody has listened to a hum with a changed note yet.
**NEXT, singing, one try, no training:** steer 2.0 with the notes of GAME (public model, MIT; owner agreed on 24 December to use it for singing). Write the rule first; judge on the 15 new singers; the hums not recognised as humming must not get worse; measure time and memory. If it misses, singing waits for new recordings. After that the paper is rewritten once, around 2.x.

**GAME FOR SINGING, one try, rule before running (`tools/version24.py`).** Candidate 2.4 = 2.3, but a recording that is NOT called humming is steered by the notes of GAME 1.0 medium (Team OpenVPI, MIT, not our work, its settings and seed as in `tools/game_worker.py`) instead of our note finder. GAME's notes are used as they are; the method (`two`) is unchanged. One arm, no settings tried. Compared with 2.0 on the same files.
*Goes in only if all hold:* (1) the 15 singers new to our finder: at least +3 points by person, range above 0, at least 2 notes helped for each harmed; (2) all 29 singers: not below 0 by person; (3) the hums that were NOT called humming (12 practice, 25 of `test2`, both sets already used) and so would go to GAME: by person at most 1 point worse than 2.0. Time and memory of GAME are measured and reported. It would be practice evidence only: the singing tests are spent, Vocadito has been used often, and we do not know whether GAME's authors trained on it. If it misses: stop, singing waits for new recordings.
*RESULT (one run): NOT PASSED, stop.* 15 new singers: 2.0 52.0, with GAME 48.7, by person -3.2 [-7.8, 1.4], 76 helped, 85 harmed (needed +3). All 29: 53.7 to 46.9, -6.8 [-10.0, -3.5], 121 / 190. Hums not called humming (37): 55.3 to 57.0, +2.7 [1.0, 5.6] (condition 3 held). GAME's own notes are a little better on the new singers (69.0 against 66.1) but that did not carry over. Cost: 14 s to start, .42 s for one second of sound, about 740 MB. 2.3 stays. Singing waits for new recordings.
*Other readers on the UNTOUCHED test hums (`tools/paper_controls.py`, both sets already spent, information only):* first test: half window 54.1, Basic Pitch 59.5, 2.0 62.3 (minus Basic Pitch +2.8 [-0.8, 6.1]); second: 55.2, 59.3, 2.3 67.9 (+8.6 [5.0, 12.1]).

**2.4, A BETTER EAR IN NOISY ROOMS (28 December, owner: make bad input usable; rule written before the check).** *Seen first (18 practice recordings, made-up noise at 10 dB, `tools/bad_input_now.py`):* 2.3 on clean hums 61.8; quiet, too loud, telephone, rain, echo 60 to 65; vacuum cleaner 53.9, clock 57.1. *Ceiling (`tools/noise_ceiling.py`):* noisy sound, but steered by what 2.3 heard in the clean version: vacuum 63.1, clock 65.2. So our models' hearing is the limit, not the noise. *Design, chosen on those 18 recordings and one take of each noise:* SwiftF0 (others' tool, MIT) is asked too; where it disagrees with the usual pitch line on 10% or more of the voice moments, the inside models get a strongly cleaned copy and SwiftF0's pitch line (`engine/noise_ear.py`). Nothing of it is handed on. No model is trained again; the routing to the note chooser is unchanged. Known kinds of tools, not our novelty.
*Check (`tools/noise_check24.py`), one look:* the other 39 practice hums and 23 singers, first 12 s, with 3 vacuum and 3 clock takes from ESC-50 not used before, one of each per recording, 10 dB. All made-up noise. Our models know these hums: only the difference counts.
*2.4 goes in only if all hold:* (1) for hums and for singers, vacuum and clock together, the distance to clean (2.3 on clean minus noisy) falls by at least half; (2) gain over 2.3 by person above 0 with range above 0; (3) at least 2 notes helped for each harmed; (4) not more recordings refused; (5) the switch stays off on all 51 clean practice hums and on the 237 hums of the two spent tests (switch only, nothing scored), so their file is exactly that of 2.3; (6) clean singers lose at most 1 point. Also shown, without a bar: washing machine and keyboard on 20 recordings.
*Added before any result was read:* the melody part returns no key and no beat, so two stand-ins of ours are shown without a bar: how well the mix of note names (weighted by length) fits the written tune, and note starts within 50 ms whatever the pitch.
*Result (one look, 226 files, `results/noise_check24/score.txt`): NOT PASSED, stays off (`NOISE_EAR = False`), the sound is exactly 2.3.*

| | clean 2.3 | vacuum 2.3 / 2.4 | clock 2.3 / 2.4 | distance to clean | gain by person | helped / harmed |
|---|---|---|---|---|---|---|
| 39 hums | 53.5 | 49.4 / 50.3 | 49.1 / 49.0 | 4.3 to 3.8 | +2.0 [0.3, 3.8] | 46 / 38 |
| 23 singers | 53.7 | 44.7 / 43.1 | 38.4 / 38.5 | 12.1 to 13.0 | -0.8 [-3.5, 1.5] | 192 / 244 |

Rule by rule: 1 no (both), 2 no for singers, 3 no (both), 4 no (one more singer refused), 5 yes for hums (0 of 288 switched on; 1 of 23 clean singers did), 6 yes. Why: with new clock sounds the switch almost never came on (4 of 62), and on singing beside a vacuum the other pitch line did harm. The gain seen on the 12 practice hums came from choosing the best of 8 settings on them. Washing machine, 13 hums, shown without a bar: 47.8 to 64.5; not a result to build on, do not go looking for noises where it works. Stand-ins, 2.3: key mix 89 clean, 84 vacuum, 89 clock (hums); 93, 86, 78 (singers). *Learned:* 2.3 itself holds up fairly well for hums beside a noise (about 4 points lost, still 17 to 18 above the untouched file) but not for singing (9 and 15 lost). Do not try a second pitch tool or a third noise repair for the models without real noisy recordings; the honest help is to ask for a quieter place. All noise here was added by us.

**2.4, SILENT PAUSES, AND THE FIRST TEST ON NEW PEOPLE (28 December).** *Data:* sung imitation set (Zenodo 5001716, CC0): ordinary people in a booth sing back 45 five-note tunes they just heard; no words. Not app use. The microphone also recorded the played tune, so everything before the voice is cut (`tools/imitation_cut.py`). The authors measured the pitch of each sung note by hand. Split locked before any sound was opened: 14 people and 30 tunes to build, 20 people and 15 tunes for the final (`results/imitation/split.json`).
*Score:* no note times exist, so notes in order only (F1 over the longest common order; notes too many count against), averaged by person. "Sung" = the hand measurements rounded. "Meant" = the played tune, moved by one whole shift per recording taken from the hand measurements, the same for every version.
*Seen on the building half (82 recordings):* our inside notes 87.6 sung, but the next part reads 49.8 untouched, 55.0 after 2.0, 52.4 after 2.3. About 5.5 notes a recording are very low notes in the pauses that nobody sang. People sang the meant semitone in only 59% of notes. Silent pauses (`component1/pauses.py`, then the loop as before): 2.0 79.5, 2.3 75.6 (= 2.4). Practice: singing 53.7 to 55.1, hums 53.5 to 54.6. **A plain volume gate at its best level (10 dB) is as good as our voice-based silence alone: 69.2 against 68.3.** So silencing pauses is a known simple step and not our claim; the loop on top adds about 11.
**IMITATION FINAL: LOCKED (28 December, before opening).** 20 people, the first 10 of the 15 final tunes, 200 recordings, one run, one look (`tools/imitation_final.py`). Versions: untouched, 1.2.0, 2.0, 2.3, 2.4 (= 2.3 with silence first), 2.0 with silence first, plain gate alone, plain gate then 2.0. The result of 2.3 is reported whatever it is.
*2.4 goes in if all hold, against 2.3 by person:* (1) sung and meant both at least +5, range above 0; (2) at least 3 recordings better for each worse (sung, more than 3 points); (3) not more refused; (4) 2.0 with silence beats the plain gate alone in sung, range above 0 (else our loop is not worth its time here).
*Decided now about the note chooser:* if 2.0 with silence beats 2.4 in **meant** with the range above 0, the chooser is switched off by default and stays only as the "other version"; its +4.7 on 117 hums is still reported next to this. Otherwise it stays as it is.
*If the plain gate followed by 2.0 is as good as ours, say so.* The other 5 tunes stay closed.

**RESULT OF THE IMITATION FINAL (one run, one look, locked files unchanged, `results/imitation/final_score.txt`): NOT PASSED AS A WHOLE. Parts 1, 2 and 3 held, part 4 did not.** 197 recordings, 20 new people, by person, sung / meant:
| untouched | 1.2.0 | 2.0 | 2.3 | **2.4** | 2.0 with silence | plain gate | plain gate, then 2.0 |
|---|---|---|---|---|---|---|---|
| 49.0 / 34.7 | 44.8 / 31.0 | 49.0 / 31.8 | 46.7 / 31.6 | **68.0 / 45.8** | 71.1 / 46.0 | 68.2 / 47.9 | 71.1 / 46.2 |
(1) 2.4 minus 2.3: sung +21.2 [18.5, 23.5], meant +14.3 [12.1, 16.2]: yes. (2) 179 better, 0 worse: yes. (3) 14 refused by both: yes. (4) 2.0 with silence minus the plain gate, sung: +2.9 [-5.1, 8.7]: **no**. Chooser rule: meant +0.2 [-0.5, 0.8], so it stays on; in "sung" it costs 3.1.
**To say openly: on these new people 2.3 was not better than the untouched file (sung -2.3 [-8.2, 1.9]).** Its earlier gains are on HumTrans hums. The low notes in the pauses hid everything else, and 14 recordings were refused.
*After the fact:* all 14 were refused for "too few notes", 9 of them one person; the plain gate scores 69 on them. On the 183 others the loop beats the gate: 76.3 against 67.2, +9.0 [6.5, 12.0], better for 19 of 20 people; 2.3 against untouched +1.9 [0.4, 3.5].
*Decision:* silent pauses go in (parts 1 to 3 were about them; part 4 asked about our loop). And a recording with fewer than three notes for our finder is no longer refused when there is at least a second of voice and the next part reads three notes or more.
**LAST CHECK, rule before running (`tools/imitation_last.py`): the 5 closed tunes, the same 20 people** (so new tunes, not new people), the finished 2.4 with the new rule for refusals, against the plain gate alone (10 dB) and 2.3, one look. *Our loop is worth having if* 2.4 minus the plain gate is above 0 with its range above 0 in sung, and not below 0 by point in meant. If not, the paper says that a plain gate does the same. No change after it.

**LAST CHECK RESULT (100 recordings, 99 scored, one look): PASSED, by a small margin.** Sung / meant: untouched 51.1 / 34.9, plain gate 70.0 / 47.7, 2.3 47.4 / 32.3, **2.4 72.7 / 50.1**. 2.4 minus the plain gate: sung +2.7 [0.4, 5.2] (14 of 20 people), meant +2.4 [0.5, 4.5]. Minus 2.3: +25.4 [21.0, 30.4], 99 recordings better, 0 worse. Refused: 7 to 0. New tunes, but the same 20 people as the final. The whole imitation set is now USED: never tune or test on it again. After the check only one thing changed: the same sound is not read twice (4 of 4 files identical).
**What may be said:** on new, ordinary people, 2.4 lifts what the unchanged reader hears from about 50 to about 70. Most of that comes from silent pauses, a known simple step; our loop adds a little on top (+2.7). 2.3 without it did not help these people. No words, a quiet booth, five notes, order of notes only (no timing). People themselves sang the meant semitone in about half of the notes, so "meant" stays low for every method.

**CHECK OF 2.4, NOTHING CHANGED IN THE METHOD (29 December).** Working checks, not a new test. *Verdict:* the component is useful, the note chooser is not proven on new people (kept, as the rule written before the test says). *Files:* the method is the one of the last check plus the read cache (hash confirmed). *Hand-over:* connector 2.4, then the live adapter of the next part from origin/main, ran on one practice hum (16 notes read; key, tempo and beats empty). The full demo with chords ran later the same day in a copy (`team_demo`): 12 of 12 clips finished; chord quality not judged. Owner: 2.4 for the demo, chooser stays. *Found:* the shared demo installs no pyworld; without it no note is held steady and only a warning says so (one sung practice clip: 11 of our 23 inside notes matched, 18 with it). *Found:* reading is mostly missed. 20 VocalSet singers reading one song text, first 8 s: sent back by the component 0, whole hum asked on the page 2, one part 5, nothing 13. These clips are now looked at for this question. *Test sounds:* read.wav and tune.wav of the page tests are not made by make_sounds.py. Slides, paper, talk and documentation/Component1_Explained were updated to 2.4.

**OPEN PARTS (27 December, rule before training; `tools/open_parts.py`).** `voice_kind.json` and `find.json` were trained on NUS-48E, which is for research only. New training data, checked on Zenodo the same day: VocalSet spoken and sung clips of the same 20 singers (CC BY 4.0), MTG-QBH (CC BY 4.0, ordinary people, laptop microphone), Vocadito (CC BY 4.0), LibriSpeech (CC BY 4.0), HumTrans hums (CC BY-NC, as for the note model). Same small logistic models, same numbers. NUS-48E is only the test (its people and microphone are new to the new models; the old ones know them). *Used in the component only if:* recogniser: at least 95% of read clips called speech and at most 6% of sung clips called speech. Finder: at least 75% of the spoken parts found (old, person left out: 80%), at most 10% of all-sung joins and at most 10% of the practice hums asked about. One training, no tuning on NUS. MTG-QBH is training data from now on and may not be reported as a test again.
*OPEN PARTS result (27 December, one training, 480 open recordings and 342 joins, tested on NUS-48E): BOTH NOT PASSED, the component keeps the old parts.* Recogniser: read clips called speech 144 of 144 (passed), sung clips called speech 11 of 144 = 7.6% (allowed 6; old 4 of 144, but the old model knows these people). Finder: spoken parts found 66.7% (needed 75; old 84.7 knowing the people, 80 with the person left out); false questions fine (3.5% of all-sung joins, 0 of the practice hums). Not tuned on NUS, and NUS has now been looked at for this question. So the licence problem of these two parts is STILL OPEN for a public release: either permission from the NUS authors, or a release without them, or a new version with a new open test set.

### Phases, each with a test and a stop rule
| Phase | Work | Done when | Stop or change if |
|---|---|---|---|
| T0 | Official test of note finding (approved) | one run, number reported as it is | - |
| T1 | More real pairs from the official training part (same six people); wrong notes that repeat as real ones do | at least 1,500 usable pairs; simulated repeats within 5 points of the real 32% | fewer than 800 pairs |
| T2 | Train the model, each person left out in turn, new songs. Also: the same try given twice (must not help), with and without the habit part, chords with the found tune | right notes: better than the **average of two** and the joint reading with the interval above zero, on real pairs | two designs fail: keep the average, report it honestly |
| T3 | Asking: replace only one phrase with the second try | unsure phrase better than a random phrase **and** better than the phrase with the lowest one-try confidence, interval above zero, on real pairs | no gain: ask for the whole tune again |
| T4 | Sound, first only 5 before/after examples (good, middle, bad) for the owner to hear: own voice moved to the found notes and beat, natural movement kept, harmony voices, band, before and after | checks below pass on 20 recordings; under 15 s | voice sounds broken: keep more of the original, or give the tune to an instrument |
| T5 | App step "sing this part once more" | browser test on desktop and phone; old path still works | not stable by 30 December: demo uses today's app |
| T6 | People: before and after listening test, beginners | needs ethics approval | no approval: say it is not tested on beginners |

**Demo on 31 December:** today's app, plus T4 and the plain average only if stable. **January:** T0 to T3 results. **By April:** T6 and the paper.

### How we judge it
- Main number: share of notes with the meant semitone, after one constant shift for the whole tune; person and song both new; 95% interval by song.
- Always beside it: one try, best single try, plain average, nearest note.
- Harm: share of right notes made wrong. Must be under 2% on good singers.
- Musical rules, checked by program for every result: every note in the key or marked as a chosen outside note; long notes on strong beats belong to the chord; harmony voices move in steps of the key and do not cross the tune; tune ends on a home chord note, or the app says it does not.
- Sound: pitch of the result within 20 cents of the target for 95% of the time; no clicks; words still understood (same speech checker before and after).

### Risks
| Risk | How we handle it |
|---|---|
| "No errors" cannot be promised. A wrong tune sung perfectly is still wrong | show confidence, let the person choose or repeat |
| The singers are music students copying a tune they heard; beginners inventing a tune may differ | say so; T6 with approval |
| Same person, same wrong idea of the tune in every try | the habit part helps only partly; report the notes wrong in both tries separately |
| Too good on bad humming because the mistakes are simulated | real pairs are the main result; simulated is shown beside it |
| "Professional" sound from a weak voice | promise "clearly better", measure with listeners |
| January is close | T2 and T3 come before polish; every phase has a fallback |

### Open questions
1. Supervisor's written yes to this new idea, and the date.
2. Ethics form: add "two or three tries of the same tune" and a before/after listening test.

---

## New main idea (23 December 2026): the Hum Reader that knows when it may be wrong
**Has it been done? The parts yes, the whole we did not find.** Searches on 23 December; MySong and Dynamic HumTrans partly read, MIDIBack first pages and a word search, the rest as summaries.

| Work | What it does | What it does not do |
|---|---|---|
| MySong (Microsoft, 2008) | Sung melody to chords. Uses all pitch samples instead of fixed notes, so small errors matter less | No learned confidence per note, never says it is unsure. Needs a click |
| Morris, Basu, Guillory (AAAI 2010) | Learns one singer's intended pitch | Needs training for each singer |
| Dynamic HumTrans (2410.05455) | Best published humming score found: 67.3% F1 | No confidence |
| MIDIBack (2609.28008), BERT-APC (2511.20006), RF-SPC (2610.11524) | Move wrong notes to the intended ones | Need a finished backing track or sung songs; honest confidence not measured |
| Uncertainty in melody estimation (2509.17375, 2505.05156, 2608.20326) | Confidence for pitch or raga | Not for intended notes, not used for chords |
| Knowing When Not to Answer (2609.04362) | Refuses to answer questions about music when unsure | Not transcription |

**Our claim, if the tests pass:** a humming model whose confidence is about the note the person *meant*, tested for honesty on people it never heard, and shown to give better chords. Do not say "first in the world".

**Three findings on 23 December, before building:**
1. An old rule left out `_D` and `_U` recordings as "pitch-shifted copies". The HumTrans paper says they are real, hummed in another octave. They are now included for training.
2. Scored with the published labels, today's rules find 63.6% (51 dev recordings), a little below the published 67.3% (official test). The earlier 72.8% used our own easier labels.
3. Confidence about single notes cannot help the chords much, even if it were perfect: +0.8 points [-1.6, 3.0] (283 hums, training songs). A true key gives +16.9 [13.5, 20.4]. On real hums a true beat gave 49 to 74 (older dev test). So the confidence must be about **key and beat**. File: `bpdr_sts/results/evidence/gate_confidence_chords.json`.

### Hum Reader, part 1: finding the notes (23 December): works
A small convolution + GRU network (221,378 numbers). 2,492 training recordings. Each of the six singers was left out once. F1, start within 50 ms, any octave:

| Test | Recordings | Today's rules | New model | Gain, 95% interval |
|---|---|---|---|---|
| Singer new, songs hummed by others in training | 398 | 68.0 | 76.3 | 8.2 [7.2, 9.3] |
| **Singer and songs new** | 51 | 63.4 | **72.9** | 9.4 [6.7, 13.1] |
| Singer and songs new, only labels that follow the score | 30 | 76.4 | **89.5** | 12.9 [8.9, 18.6] |

Better for 6 of 6 singers. One seed so far. Chords do not improve from this alone: -1.1 [-5.0, 2.9] on real hums.

**The published labels have faults.** In about a third of the recordings (789 of 2,324) the label times jump by about 1.5 beats against the score, and only 57% of hummed notes agree in pitch, against 93% in the others. We find them from the labels alone (`reader_labels.steady`), never from our model. Always report both: all published labels (to compare with others) and the steady ones. Not yet checked by ear.

### Hum Reader, part 2: the Beat Judge (23 December): works, not finished
It lists possible beats, scores each one, and adds the chances of options that are the same beat. Singer **and** songs new, 288 steady hums, 169 songs, one seed:

| | Today's rules | Beat Judge v1 |
|---|---|---|
| Right place in the bar | 40.3% | **61.1%**, gain 20.8 [12.7, 29.2] |
| Tunes that start on beat 1 (232) | 38.8% | 68.1% |
| Tunes that do not (56) | **46.4%** | 32.1% |

- No singer gets worse; F02 stays at 30% with only 10 hums.
- Too confident: when it says 90% or more, it is right 79.8% of the time (36% of hums).
- It leans on "a tune starts on beat 1", which is a habit of HumTrans (81%) and not of other written tunes (27%). Version 2 also learns from written tunes with human-like timing.
- Adding equal options together was decided after seeing that the first confidence was useless; these are development numbers.
- Left out for now: 3 beats a bar, and hums whose labels do not follow the score.

### Hum Reader, part 3: the Key Judge (23 December): works
Same idea with 24 keys. Singer and songs new, 316 steady hums, 192 songs, one seed. The true key is worked out from the written tune, so it is an estimate.

| | Today's rules | Key Judge |
|---|---|---|
| Real hums, exact key | 75.0% | 76.6%, gain 1.6 [-3.8, 6.9]: no clear difference |
| Bad hums (simulated), exact key | 13.9% | **25.3%**, gain 11.4 [6.1, 16.6] |
| Real hums, 70% sure or more | 39.6% of hums, 96.0% right | **59.2% of hums, 92.5% right** |
| Bad hums, 70% sure or more | 14.9% of hums, 23.4% right | 2.8% of hums (too few to score) |

So it knows when it cannot know. The 70% line was read from these same results, so it must be fixed now and tested again on the final test.

### All three together: chords (23 December, Beat Judge v1)
288 real hums, singer and songs new. Same chord as for the written tune:

| | Today | All three | True key and beat |
|---|---|---|---|
| Real hums | 53.5 | **59.5**, gain 6.0 [1.5, 10.5] | 76.6 |
| Bad hums (simulated) | 12.1 | 14.4, gain 2.4 [-0.9, 5.5] | 47.3 |

- On real hums the gain comes from the beat (+5.2 [1.5, 8.7]), not from the key (-0.2 [-2.3, 1.8]).
- Confidence is useful: when key and beat are both 70% sure (118 of 288), the chords score 71.1; when not, 51.4. When not sure, the app should use the starting chord and count.
- File: `bpdr_sts/results/reader/whole_beat.json`.

### Is it useful to ask only when unsure? (23 December, Beat Judge v1, no new training)
Upper limit: the person who is asked gives the true key and beat. 288 real hums; same chord as our picker gives for the written tune:

| Share of hums we ask about | Ask the least sure | Ask at random | Difference |
|---|---|---|---|
| 0% | 59.5 | 59.5 | |
| 10% | 62.7 | 61.2 | 1.5 [-0.0, 3.4] |
| 20% | 64.9 | 62.9 | 1.9 [-0.2, 4.2] |
| 30% | 67.7 | 64.6 | **3.1 [0.9, 5.4]** |
| 50% | 70.3 | 68.0 | **2.3 [0.2, 4.4]** |

- The useful part is the **key** confidence. The beat confidence alone is no better than random (30%: 0.1 [-1.9, 2.3]).
- On simulated bad hums it is not better than random; almost every bad hum needs help.
- Real people will not always give the true answer, so the real help will be smaller. Several shares and signals were tried, so this must be tested again on the final test.

**Beat mistakes (v1):** right 61%, one beat off 14%, half or double speed 11%, right one not in the list 5%, the rest 9%. Tunes that do not start on beat 1: one beat off 32%.
**Lost chord points:** all three 59.1 (exact key label here); true key 68.0; true beat 66.5; both 76.6. The key now costs a little more than the beat.

**Corrections:**
- "New songs" is true for the Beat Judge and the Key Judge, but for the note finder only 23 of these 288 hums have a new song; it heard the others from other singers. Those 23: 68.3 with all three.
- The chord score compares with our own picker's chords for the written tune and an estimated key, not with a composer's chords.
- Only hums with steady labels are used, and no tunes with 3 beats a bar.

### Rule for choosing Beat Judge v1 or v2 (written 23 December, before the full v2 result was seen; five of six raw part scores had been seen)
Compared on the same 288 hums, paired by song. Keep v2 only if both are true:
1. tunes that do not start on beat 1: v2 minus v1 is above zero with its whole interval;
2. chords with all three models: v2 minus v1 is not below -2 points.
Otherwise keep v1. At most one more change of the beat model after this, then the method is frozen. These 288 hums are used again and again, so only the final test counts.

**Result (23 December): v1 stays.** v2: 63.2% right (v1 61.1), tunes not starting on beat 1: 30.4% (v1 32.1), difference -1.8 [-9.5, 6.7], so rule 1 fails. Chords -0.7 [-2.5, 0.9]. v2 is a little more honest (Brier 0.194 against 0.228 before correction; 0.199 against 0.202 after). In both, the surest half of the hums is right about 80%, so **"sure is right 90% of the time, for half of the hums" is not met for the beat**, and correcting the confidence cannot change that.

### Last change of the beat model: v3 (rule written before training)
Same as v2, but half of all training tunes start on beat 1 and half do not, for real hums and written tunes. Real users will not all start on beat 1, so the main number is the plain average of the two groups. Keep v3 instead of v1 only if: (a) that average is higher than v1 with its whole interval above zero, and (b) chords with all three are not more than 2 points below v1. If not, v1 stays and the beat model is frozen.

**Result (23 December): v1 stays and the beat model is frozen.** v3: 62.2% right (v1 61.1). Tunes not starting on beat 1: 42.9% (v1 32.1), difference 10.7 [0.0, 23.0]. Average of the two groups: +4.7 [-1.3, 11.4], which includes zero, so rule (a) fails. Rules of today: 46.4% on those tunes, still better. Written in the paper as: balanced training may help tunes that do not start on beat 1, not shown with 56 hums.

**Key Judge, three runs:** exact key on real hums 76.6, 76.6, 78.5 (rules 75.0); averaged 77.8, gain 2.9 [-2.7, 8.5], not clearly better. 70% sure or more: 59.2 / 56.6 / 61.1% of hums, right 92.5 / 92.7 / 90.7%; averaged 56.6% of hums, 92.7% right. Bad hums averaged 24.4 against 13.9, gain 10.4 [5.5, 15.4]. **The key part of check 4 is met in development.**

**Final test:** draft in `bpdr_sts/declarations/hum_reader_official_test_DRAFT.json` (769 recordings, 25 songs, none in the official TRAIN part; 205 recordings by M03-M05). Not opened. Needs the hashes of the final models and the owner's yes.

**For the app and the final test (decided before the averaged chord result):** note finder 1 model; Key Judge and Beat Judge v1, three runs each, chances averaged; key "sure" from 70%.

### All settings final: chords (23 December) and switched on in the app
288 real hums. Three runs averaged: **60.2 against 53.5, gain 6.8 [2.3, 11.1]**. Single runs: 59.5, 58.2, 61.1, each with its interval above zero. Beat: 61.1, 60.4, 63.2%; averaged 62.8%. Asking the least sure 30%: 68.4 against 65.1 at random, +3.3 [1.0, 5.6]. Simulated bad hums: 15.2 against 12.1, +3.1 [-0.2, 6.4], not shown. File `models/hum_reader/app.pt`, sha256 7d46c110...f80f. All 17 test files pass; browser flow on desktop and phone works in 1 to 3 s.

**Singing (Vocadito, 40 phrases, never used in training):** no clear change. Notes 57.9 against 58.9 [-5.0, 3.1]; exact key with the Key Judge 45.0% against 42.5% for today's rules. When sure it was right 7 of 10 times, too few to trust. The note model finds fewer notes in singing (65% of the labelled number). So the gains are for humming; do not claim them for singing.

**Scoring made equal to the published code (23 December):** their "any octave" moves the whole recording, ours had let each note choose. With their rule (`tools/published_score.py`): new singer and new song 72.9 (rules 63.3), labels that follow the score 89.3 (76.3), song heard from others 75.5 (67.0). **Exact octave is low: 24.4 on new songs, 63.8 on heard songs**, because people hum in another octave than the score. Compare only the any-octave number with 67.3.

### App side (built 23 December)
`src/bpdr_sts/reader_app.py` runs all three models (about half a second a hum). `/api/tune` uses them when `models/hum_reader/app.pt` exists, otherwise the older rules. The page shows three chord versions by key, says so when the key is less than 70% sure, and has "Chords change at the wrong time" for the next beat. A starting chord and count always win over the models. `tools/build_app_reader.py` makes the file from the final models. To go back to the older rules, move `app.pt` away.

**Final test:** one declared run on the official test set. M03, M04 and M05 were never used, so they are the only unseen singers. All three are men; report each one.

**Data:** more HumTrans recordings of the same allowed singers, training songs only (`datasets/humtrans_r2`, rule in its declaration).

## The idea in one sentence
Anyone can talk, hum or sing into the system. A model measures, moment by moment, **how much real tune the voice contains**, and the system trusts the voice only that much.

Working name: **Melody Evidence Model**.

## Why it matters
Today the user must say what they are doing, and the app is often sure when it is wrong. The next components then build chords on a wrong key without knowing it.

| What the voice contains | What the system does by itself |
|---|---|
| Strong tune (good singing) | Keeps it |
| Weak tune (off-key, unsure) | Keeps the clear parts, repairs the rest with the starting chord and musical knowledge, marks what it is unsure of |
| No tune (speech) | Says so. Then it makes a new tune and says so |
| A mix in one recording | Treats each part differently |

## What we measured before proposing it (22 December, pilot)
| Question | Result | Meaning |
|---|---|---|
| Can speech and singing be told apart without asking? | 98.6% right on 288 clips, singers and songs not used in training (NUS-48E, 12 singers) | The question on the page can go. It is easy, so it is **not** the research claim |
| Is it enough to know the type of user? | +1.9 points of right chords [0.5, 3.1] | Little gain. Do not build the research on user groups |
| What if every recording were trusted exactly the right amount? | +11.9 points [10.7, 13.4] | The most that is possible: a perfect choice that knows the answer. This is where the room is |
| Can the app learn when it is wrong about the key? | "80% sure or more" but wrong: 40 of 85 before, 0 of 12 after. Sorting right from wrong (AUC) 0.70 to 0.79, gain 0.09 [0.04, 0.13] | The idea works in a very simple form (7 numbers, logistic regression) |

Limits: bad humming is simulated; one dev set of 45 songs, used many times before; the simple model became careful and says "80% sure" only 12 times. Scripts: `bpdr_sts/tools/pilot_evidence/`. Results: `bpdr_sts/results/pilot_evidence/`.

## What is new, and what is not
**Claim to test:** training on *paired* voices (the same person reading and singing the same words, and controlled steps in between) teaches a model how much tune evidence a voice contains, better than training on the same data without the pairs.

This continues the signed proposal. BPDR trains with paired versions of one recording, so that the answer changes only when it should. Here the pairs go from speech to singing.

| Already done by others | Not found in our short search |
|---|---|
| Finding intended notes from musical context: [BERT-APC](https://arxiv.org/abs/2511.20006) | One evidence scale from speech to singing, learned from pairs, that decides how far to trust the voice for harmonisation |
| Deciding if each sung note needs a change, and using the confidence in the key to guide it: [music-constrained sequence editing](https://arxiv.org/abs/2610.11524), October 2026. **The closest one.** Singing only, no speech, no read-and-sung pairs, no check that the confidence is honest | |
| Uncertainty in melody estimation: [Disentangling uncertainties](https://arxiv.org/abs/2509.17375), [Histogram](https://arxiv.org/abs/2505.05156) | |
| One model for speech and singing *generation*: [Vevo2](https://arxiv.org/abs/2508.16332) | |
| A singer's intended pitch with a per-user error model: Guillory et al., AAAI 2010 | |

Read on 22 December: papers 2509.17375 (full), 2511.20006 (in part), 2508.16332 (in part) and 2610.11524 (first pages and a word search). Guillory et al. only as a summary. **None of them uses read-and-sung pairs or decides how far to trust a voice that may be speech.** The owner must still read them in full. Never say "first in the world".

## The model
- **Input:** pitch, voicing, loudness and pitch movement every 20 ms. **Transformer encoder**, small enough for this laptop.
- **Output, over time:** pitch evidence and timing evidence (0 to 1). **For the recording:** how likely the key, beat and each note are right.
- **Trained with:**
  1. *Order:* closer to singing must give more evidence.
  2. *No change:* moving the pitch up or down, adding noise, or breaking note boundaries wrongly must not change it (from BPDR).
  3. *Honesty:* "80% sure" must be right 80% of the time.
- **Used for:** choosing between the voice, the starting chord and musical knowledge, for each part of the recording.

## Data
| Set | Use | Note |
|---|---|---|
| NUS-48E: 12 singers, 48 songs read and sung | Pairs for training | Its test singers were already used, so it cannot be the final test |
| HumTrans training songs | Humming with known tunes | VALID, TEST and M03 to M05 stay closed |
| POP909, Nottingham | Musical knowledge | Downloaded |
| MIR-1K: 19 people, mostly untrained, 110 songs read and sung (Chinese) | Independent test. Used once for speech or tune. Keep it closed for the model until the design is fixed | Licence not stated. The author is asked before anything is published |
| Our own singers | Final proof | Needs ethics approval |

Traps: split by singer **and** song; compare speech and singing only inside one dataset, or the model learns the microphone; pass every clip through the same voice tool, or it learns the tool's sound.

## Phases
| Phase | Done when |
|---|---|
| **1. The app stops asking** (by 31 December) | One record button. The app says "We heard speech / humming / singing", with one tap to correct it. At least 95% right on held-out singers, including humming. The four closest papers are read in full |
| **Phase 1 status, 22 December** | **Built.** Speech or tune, decided in about 1 s. Never-seen MIR-1K, 19 people: speech 110 of 110, singing 104 of 110, and 156 of 156 right when at least 80% sure. Weak: Vocadito singing taken as speech in 7 of 40; humming against singing only 69% (the app treats them the same). `bpdr_sts/results/voice_kind/` |
| **2. The model** (January, before the presentation) | Trained with 3 seeds. Compared with the same model without pairs, and with the simple 7-number method |
| **3. Live view** (January) | While playing the recording, the page shows evidence over time, and unsure notes fade |
| **4. Real people** (after ethics approval) | The study is done, or reported as a pilot |
| **5. Paper and final system** (April) | Every number comes from a saved result file |

## How we judge it (fixed on 23 December, before any training)
This replaces the version of 22 December, which promised more than the data allows.

- **Main measure, only one:** Brier score of "is this note right?" for the notes the app writes (`read_hum`, version `song`). Lower is better. The key is a second measure.
- **Test:** the 45 dev songs. The songs are new to the model, **the six singers are not**. A test with unseen singers is saved for one declared run after the design is frozen.
- **Three models, same size, steps and seeds (3):**
  - **A:** humming only.
  - **B:** A, plus the read and sung recordings with simple labels, without saying which belong together.
  - **C:** B, plus the paired steps. This is our method.
- **The claim holds only if** C beats B, with the 95% interval above zero over songs, in all 3 seeds. A shows if the extra recordings help at all.
- **C must also beat a simple note method** (how sure the rules are, steadiness, length and voicing). If not, we use the simple one and say so.
- **The pairs:** sounds are lined up between reading and singing. Pitch movement and sound length are then changed **separately**, in steps. Pitch evidence may only follow the pitch steps; timing evidence only the length steps. The steps are an order, not true values.
- **Groups that stay together** (they share songs): ADIZ+SAMF, KENN+MCUR, MPUR+ZHIY, and the other six singers. The older split mixed them.
- **No tricks from the simulator:** training uses random strengths of bad humming. `half_read` is never used in training. Real hums are reported first.
- **Gate before training:** a small evidence score learned from the pairs must improve the simple note method on *training* songs, tested by song. If not, stop and rethink.
- **Safety:** at most 5% of right notes in good singing may become wrong.
- **Stop rule:** two designs at most.
- **Label rule (added 23 December, before any training):** hummed notes after the part that HumTrans labels are unknown, so they are left out. The first gate run counted them as wrong by mistake and failed; that result is kept in `bpdr_sts/results/evidence/gate_wrong_labels.json`.
- **Gate result:** passed on 15,205 notes from training songs, but the gain is small. Error 0.1633 (simple) to 0.1620 (with paired evidence), gain 0.0013 [0.0006, 0.0019]. Better than speech-or-singing labels by 0.0010 [0.0004, 0.0016]. The ten raw numbers do just as well (0.1619), so the pairs add no unique information yet.
- **Design 1:** each model starts from the simple note method and may only correct it. The last training step to keep is chosen on training songs set aside, never on the dev songs.

### Result of design 1 (23 December): the main claim FAILED
Error on 11,559 notes from 45 dev songs, average of 3 seeds. Lower is better.

| | Simple method | A: humming only | B: + plain labels | C: + pairs (our method) |
|---|---|---|---|---|
| All | 0.2376 | 0.2189 | **0.2149** | 0.2328 |
| Real hums | 0.0717 | **0.0562** | 0.0641 | 0.0704 |

- **Real hums, which we report first:** A (humming only) is best. It beats the simple method by 0.0156 [0.0119, 0.0196]. B is worse than A by 0.0077 [0.0034, 0.0140]. C is not clearly better than the simple method: 0.0013 [-0.0005, 0.0032].
- **All together:** C is worse than B by 0.0179 [0.0112, 0.0236] in all 3 seeds, and worse than A by 0.0137 [0.0090, 0.0185]. It beats only the simple method, by 0.0048 [0.0030, 0.0065].
- B leads overall because of the strongly simulated bad hums. On mild mistakes no model beats the simple method.
- **What we may say:** this way of training with pairs hurt. It is not proof that pairs can never help: C heard 3 pieces in 9 forms per step while B heard 27 different pieces, and C had a larger extra loss.
- On two people never heard, C put the steps in the right order 95 to 99% of the time (B 81 to 83% for pitch). C was trained on the same kind of steps, so this alone is not proof of real evidence.
- A may be useful as a note checker, but its six singers were all in the training data. It is not shown to work for new people.
- The dev songs have now been used. Any final claim needs the one declared run on an unseen singer. Files: `bpdr_sts/results/evidence/result_design1.json`, `result_design1_more.json`.

### Is a second design worth it? (rules written 23 December, before looking)
No new training. Real hums of the training songs that were set aside get damaged pitch only, or damaged timing only.

1. **Separate:** in all 3 seeds of C, the matching evidence falls in at least 80% of hums, and the other one moves less than half as much. C must be more separate than B.
2. **Useful:** pitch evidence must improve the guess "is the key right?", and timing evidence the guess "is the beat right?" (at least 60% of note lengths right), beyond the simple numbers. The 95% interval over songs must be above zero, and C must do at least as well as the ten raw numbers.

If either fails, **stop**: no second design, keep the simple method, and report the negative result.

### Result of that check (23 December): FAILED, so we stop here
25 real hums from 15 set-aside songs, in 9 forms each. Small, but not close.

- **Separate: no.** When the pitch was damaged, C's pitch evidence fell in only 16 to 28% of hums (needed 80%). When the timing was damaged, its timing evidence fell in 8 to 12%. Mostly they went up.
- **Useful: no.** Adding C's evidence made the guess "is the key right?" worse, by 0.0243 [0.0050, 0.0387]. For the beat there was no gain: -0.0064 [-0.0311, 0.0058].
- **Likely reason (not tested):** reading to singing mostly means longer sounds and wider pitch movement. That is not the same as in tune and on the beat, so the model learned the wrong thing for hummed tunes.
- **Decision by the rule:** no second design of the paired model. It does not go into the app. Files: `bpdr_sts/results/evidence/second_design_check.json`, `bpdr_sts/tools/check_evidence_transfer.py`.
- **Open:** the main research idea must be chosen again by the owner.

## Risks
| Risk | What we do |
|---|---|
| The Transformer loses to simple rules again (One Tune did) | The simple method already works, so the app and the finding are safe |
| Only 12 singers with pairs | Many controlled in-between steps; ask for MIR-1K |
| In-between voices are artificial | Say so. Real people in phase 4 |
| Speech to melody is outside the signed proposal | The supervisor agreed, according to the owner. Get it in writing |

## Rules
Work only on Component 1. No recordings of people before ethics approval. Closed test sets stay closed. Nothing is shown as proven before its test.

## Decisions
| Date | Decision | By |
|---|---|---|
| 22 Dec 2026 | The app must not ask what the user is doing | Owner |
| 22 Dec 2026 | Combining existing tools is not the research claim | Owner, and the signed proposal |
| 22 Dec 2026 | User type alone is not the research claim, because knowing it gains little | From the pilot |
| 22 Dec 2026 | The Melody Evidence Model is the main idea | Owner |
| 22 Dec 2026 | When someone only speaks: make a new tune straight away, marked "We made this tune", with one tap to hum instead | Owner |
| 22 Dec 2026 | Download MIR-1K if the author's site offers it, then email the author. Not shared or published before the author answers | Owner |
| 22 Dec 2026 | Speech is part of the research. The owner says the supervisor agreed (date to be added), and that the work must be something new | Owner |

## Open questions
1. The date the supervisor agreed, so that it can be written here.
2. Is the idea really new? Read the closest papers in full before saying so (phase 1).

### OWNER'S COMPLAINT: ROBOTIC, OLD-TV NOISE, WORDS NOT CLEAR (29 December)
Both takes were heard as talking, and the owner listened to the made-up tunes ("Idea 1 to 3"), not to the repair of 2.4 (no `accepted.wav` was made). Two faults found and repaired in `voice_page` only; `component1` is unchanged:
1. A knock, breaths and room noise were taken for syllables and sung on notes, up to 2.5 times louder. `better.only_voice` leaves them out (voiced share under 25%, or 20 dB under the loud syllables): 29 to 21 syllables on the first take; 97.3% of 1,226 syllables kept on 48 clean read clips.
2. All 6 takes recorded at 48 kHz start with about 1.2 s of noise, 8 to 74 dB above the later quiet moments. The page now opens the microphone 1.5 s before it records; when a part is hummed again it opens while the example plays.
Not repaired: a made-up tune holds talking on flat notes, so it still sounds robotic. A breath with a real pitch still gets through (one in the first take). Whether the words are clear in the raw recording is not known: the speech program could not read it, so no word score is given. Tests: 24 page and 3 browser passed. The owner has not listened yet.

**Later the same day, "shaky, like a microphone that is not tuned":** again a made-up tune, but the fault is already in the raw recording. Voice against noise (Praat, middle value): the owner's three takes of 29 December 3.0, 6.4 and 7.9 dB; older takes 16 to 23; 48 read clips lowest 8.0, 51 practice hums lowest 11.9. The newest take has a low drone at about 100 Hz for 3.5 s and a far, soft voice. The page now asks first, under 8 dB: record again, or use it anyway. The limit comes from the 99 good recordings, but it sits right at the lowest of them, so a few good takes will also be asked. The microphone now settles 2.5 s. Page only; `component1` unchanged. Tests: 25 page and 4 browser passed.

### 2.5, WEAK "LA LA LA" MADE INTO A MUSICAL HUM (29 December; owner's wish; rule written before any run, `bpdr_sts/tools/weak_hums.py`)
**Wish:** untrained "la la la" becomes a proper musical hum that the system can use; if there is no tune in it, ask again. 2.4 stays the demo version unless a locked test passes.
**Two ways to choose the notes, 120 gate hums, person and song left out, first 10 s, against the present chooser (arm A, 3 runs):**
- *K, no training:* the notes are chosen together with a scale. Every one of the 24 keys gives a bonus to notes in its scale; the key with the highest sum wins. The size of the bonus is chosen on the other five people.
- *R, one training recipe:* as arm A, but each hum's own mistakes are made 1 to 2.5 times larger during training (for learning only). 3 runs.
**Worst third:** the 40 hums whose sung pitches lie furthest from any even semitone grid (no labels used). Real mistakes, nothing made up.
**A way goes on if:** worst third at least +3 points of right semitones by person with the range above 0, at least 2 notes helped for each harmed, and at most 1 point lost on the other 80.
**Too vague, ask again:** signals tried: certainty of the chooser, fit to a scale, distance to the semitone grid. Limit set so that at most 10% of the gate hums are asked. It goes in only if the asked hums have clearly fewer right semitones than hums asked at random and than those asked by the distance to the grid alone.
**Then one look** on M03 to M05 (never used for the chooser), if songs and finder allow it. Three men: little can be claimed. `test2` and the imitation set stay shut.

*Seen first (29 December):* way K failed on the gate hums (-0.1). 55 recordings of untrained people (Tararira build singers): the recogniser calls only 2 "humming", so the chooser is never used for them. With the chooser on, two people singing the same song agree more (15.3 to 20.6; different songs 14.1 to 16.3; all 12 songs up).
**Routing check, rule before scoring:** the chooser for ALL casual tunes without clear words, against rounding, on the 4 build singers with the strict ruler (first 12 s). Good if lift (right song minus wrong songs) is above rounding for at least 3 of 4 singers and at least 2 steps of time are gained for each broken. Then the 6 closed singers once as the confirmation (they were opened once on 23 December for another question, never for the chooser): lift above rounding by singer with the range above 0, and 2 gained for each broken.
*Result, routing:* build singers right 61.9 to 71.2, lift +3.7 [-1.2, 8.6], 3 of 4 singers, 914 gained / 341 broken: rule met. **Closed singers, one look: right 63.8 to 74.5, wrong song 50.8 to 59.2, lift +2.3 [0.9, 3.5], 814 / 231: PASSED.** Most of the plain gain is also seen with a wrong song, so only the lift is quoted. Trained singers with words were harmed before (27 December), so this is for the page of untrained people, not for `prepare()` by default.
**Too vague, rule before the check:** certainty = mean highest chance of the chooser over the notes. Limit = the 10% point of the 4 build singers, rounded down. Check on others: 20 VocalSet readers (first 8 s) and 24 LibriSpeech readers asked at least 70%; the 6 closed singers asked at most 15%.
*Result, too vague (limit .61):* practice hums 0 of 51 asked, closed singers 3 of 51 (bar met), but readers only 7 of 20 and 15 of 24, together 50% (**bar of 70% NOT met**). Kept as a question that never stops anybody, not as a detector. On the 120 gate hums the 12 least certain have 78.7% right semitones against 91.4 for all (at random 80.8 to 98.5).
*Whole component, what the next reader hears (`tools/weak_end.py`, 12 clips of the 4 build singers, a check, not a test):* untouched 56.5 right, 2.4 as it is 59.2, 2.4 with the chooser on 67.3; lift over wrong songs 12.1, 13.5, 16.1. Singer 08 got worse (76 to 71).
*Built (29 December), page only:* the page asks `prepare(notes="meant")` ("Try another version" gives the sung notes back); a take under the limit is asked to be hummed again; still unsure after that = a warning. `prepare()` and the demo connector work as 2.4 (same files, checked on 2 hums); it now also reports `tune_certainty`. Tests: 30 component, 27 page, 4 browser passed.
*Way R (own mistakes made larger in training), 18 runs: FAILED.* Worst third 90.2 to 91.1, +0.9 [-0.1, 1.8] (3 needed), 20 helped, 9 harmed; the rest -0.6 [-1.2, 0.0]. The present chooser stays. No more training on these hums. M03 to M05 were not opened.
*Owner's decisions built the same day:* still no tune after two questions = nothing is handed on, with "Use it anyway"; the ideas button is hidden (page address with `?ideas` shows it for tests).

### 2.6, faults seen in the owner's take of 29 December 20:23 (rule written before any score)
Not the chooser: the steps around it. The owner hummed nothing special, so that take has no right answer; it only shows faults and is never scored.
- **A. Edge:** 0.3 s of silence is put in front inside `listen`, because a note that starts at the edge of the file is lost.
- **B. Border:** when the chooser is used, a note close to the border of two semitones may be steadied too (`repair` skipped it).
- **C. Slides:** a note whose pitch climbs or falls more than 1.5 semitones takes the pitch of its last part instead of its middle. Tested on notes first; built only if it passes.
All only when the page asks for a version by name; `prepare()` as the demo calls it stays byte for byte the same.
*Check:* the practice clips of the 4 build singers with a found song (55 at most), all of them, whole component, what the next reader hears in `accepted.wav`, against the written tune. Keep A+B when right notes do not fall (mean by singer at least equal), the lift over wrong songs does not fall by more than 0.5, no singer loses more than 3 points, and extra notes (that match no true pitch) do not rise. These singers were used before, so this is a repair check, not proof. Closed singers and test2 are not opened.
*A+B, 54 clips: kept.* Right 68.1 to 68.5, wrong song 51.3 to 51.1, lift 16.8 to 17.4, extra notes 10.2 to 10.0 a clip; by singer +1.0, -2.4, +2.3, +0.8. *C: dropped before building:* on 136 sliding notes the chooser is right in 54%, the last part in 42%, the middle in 40%.
**D. Short bits (rule written after seeing that 113 of 136 bits under 0.12 s outside our notes are not right, so the limit comes from these clips):** they are made silent, and put back when the reader then hears fewer of our notes. Keep D when extra notes fall by at least 0.5 a clip, right falls by at most 0.3, lift by at most 0.5, no singer loses more than 3.
*D, 54 clips: FAILED its rule and was taken out.* Extra notes 9.97 to 9.84 a clip (0.5 less needed), right 68.5 both.
*Built in the page as well:* the last moments before "Stop" appears are kept when somebody started early; a listening voice made by moving the person's own waves (`voice_page/natural.py`; tone damage with the pitch unchanged 1.5 dB against 3.8 for the synthesiser on the owner's take, but 4.0 against 4.3 and 4.2 against 4.3 on two older ones; not yet judged by ear); the notes the next part hears before and after, as tones.
*What is left:* of about 10 extra notes a clip, 4.8 are notes we choose wrongly ourselves, 2.7 are ours right but read differently, 1.8 lie outside our notes.

### Speech-like singing, state on 29 December
Joined recordings (12 people, 24 each; the finder learned from these people, so this is kinder than new voices): a spoken middle led to a question in 23 of 24, all sung 0 of 24 asked, all read 24 of 24 asked for the whole tune. The new "no tune" question had turned 3 of the 24 from "hum this part" into "hum it all"; repaired the same day. Real half-sung voices are still untested; waiting for 5 takes of the owner.
**What to do with the takes (written before they exist):** for each take note which question the page asked and whether that was right by the owner's word; compare the notes the next reader hears from the take alone and from take + hum with the hum of the same song. Nothing is tuned on them before that is written down.
