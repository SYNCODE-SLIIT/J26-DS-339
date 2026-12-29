# Clean what we hear, protect the file

> **Update, 28 December 2026, after this report was written.** The "first build" below (stronger filter plus SwiftF0 on a private copy) was built and tested once on 39 hums and 23 singers with new made-up noise. It **did not pass** and is switched off: hums came only 0.5 points closer to a clean recording, singing got worse. See `PLAN.md`, "2.4". The page changes (asking once or twice, never the raw file) are built.

A bad recording mostly breaks **our own note finder**, not the fixed note reader in the next component. That is what our small check of today shows, on hums with made-up damage. So the best first step is not to clean the file we hand on. It is to make a private clean copy, find the notes in that copy, and use those notes to guide careful edits of the original recording. Do not run a speech denoiser on the hand-over file: one of them removed large parts of our clean hums, and published tests also show weaker results on singing than on speech. If the tune is missing, no cleaning can bring it back, so the app must ask for one short new hum. If the user says no, the next component still gets our best checked version, never the raw file. "As good as a clean recording" is not proven yet, and today only the notes can be checked with the next component's own code, because it returns no key and no beat.

**How to read this report.** "Our check" means a small test on our own computer. It used practice recordings that our models already know, and damage made by a program. It shows where to look. It is not proof for real rooms or new people. "Unverified" means nobody opened the original page or paper to confirm the claim.

## Our note finder breaks before the fixed reader does

Our check used 12 hums, each up to 12 seconds, and version 2.3. The score is the share of right notes (F1, 0 to 100, higher is better). A note is right when its start is within 50 ms and it is exactly the right semitone. The right notes come from the written tune, moved to the key of the person. The vacuum, clock and rain sounds were 10 dB weaker than the voice.

| Hums | Fixed reader on the raw file | Fixed reader after 2.3 | Our own inside notes | Recognised as humming |
|---|---|---|---|---|
| Clean | 41.5 | 61.8 | 77.5 | 12 of 12 |
| Vacuum cleaner | 35.5 | **53.9** | **59.6** | **1 of 12** |
| Clock ticking | 42.5 | **57.1** | **56.7** | 12 of 12 |
| Rain | 42.6 | 65.4 | 74.7 | 10 of 12 |
| Echo (0.6 s) | 44.3 | 60.2 | 73.7 | **2 of 12** |
| Quiet (30 dB down) | 41.2 | 62.4 | 77.5 | 12 of 12 |
| Too loud (clipped) | 42.9 | 61.7 | 76.5 | 8 of 12 |
| Telephone sound | 41.0 | 61.0 | 76.4 | 12 of 12 |

Source: `tools/bad_input_now.py`, results in `results/bad_input_now/`, 28 December 2026.

The raw reader falls clearly only with the vacuum cleaner. Our inside notes fall by about 18 to 21 points with the vacuum and the clock. The vacuum and the echo also hide the fact that the person is humming. Then the part of 2.3 that chooses the meant note does not switch on. With echo the final score fell by less than 2 points, with the vacuum by about 8. So work on the vacuum first.

A second check makes the cause clearer. We kept the noisy file, but guided the edits with the notes heard in the clean version. The reader then scored **63.1 with the vacuum and 65.2 with the clock, against 61.8 for the clean recording** (`tools/noise_ceiling.py`). Six sung recordings showed the same pattern. So at this noise level the noise inside the file is not the main problem. Our own hearing is. Real users have no clean version, so this is a limit to aim for and not a result.

**What a private clean copy can do.** These scores are for our inside notes only. They come from another program and are scored on their own, so do not compare them with the table above.

| Hums, inside notes | As today | Stronger noise filter on the private copy | Same filter plus the pitch line from SwiftF0 (1 of 8 settings) |
|---|---|---|---|
| Clean | 70.7 | 70.7 | 70.5 |
| Vacuum | 59.2 | **69.7** | 70.5 |
| Clock | 50.2 | 53.0 | **67.5** |

Source: `tools/noise_ear.py` and `tools/noise_ear2.py`. SwiftF0 is a pitch finder made by others. The last column shows the setting that was best for the clock. It looks too good, because 8 settings were tried on the same 12 hums. The stronger filter also helped the humming check with the vacuum: it found 7 of 12 hums, not 1. But on clean hums it found only 9 of 12, not 12, so this part needs care. The singing part of the SwiftF0 test was not finished, so it is not shown. With the stronger filter, six sung recordings also improved (vacuum 49.0 to 61.6, clock 45.1 to 53.9). **The next step is still open: nobody has checked yet if better inside notes give a better hand-over file.**

**The published numbers agree only in part.** In a test with 4,431 sung and hummed queries, pYIN stayed at 90% with pub noise at 15 dB and fell to 79% at 5 dB ([Molina et al. 2014](https://archives.ismir.net/ismir2014/paper/000147.pdf)). But a newer benchmark puts pYIN last of 18 ranked pitch finders. Its score falls by 0.27 with background sound and only 0.07 with echo ([Pitch Detection Benchmark](https://github.com/lars76/pitch-benchmark/blob/main/BENCHMARK.md)). That benchmark was made by the author of SwiftF0. Neither one used our reader's window of 4096. So very loud noise can still hurt the reader. We must also test 5 dB and 0 dB, not only 10 dB.

**Loudness needs little work for the reader.** The next component's code already sets every file to the same peak level (`src/melody_understanding/audio.py`). Making the file louder helps people and our own models, not the reader. Our "quiet" test was also easy, because we only turned the volume down. A real quiet recording has noise close to the voice.

## Use three sounds and gentle tools

The component should keep three separate sounds. This is the main design advice of this report.

| Sound | Who uses it | What may be done to it |
|---|---|---|
| **Private copy** | Only our own models | Strong noise filter, SwiftF0 pitch line, same volume for every file |
| **Hand-over file** (`accepted.wav`) | The next component | Only edits that the fixed reader confirms. Same length and timing |
| **Listening file** (`listen.wav`) | People | Gentle noise filter, notes in tune, no short cuts in the sound |

**Why not clean the hand-over file?** Common noise tools can hurt singing. In one study the noisy singing had a quality of 27.4 dB (SI-SDR, higher is better). The tool noisereduce lowered it to 8.1 and RNNoise to 6.6. A model called HDemucs, trained again with voices and music, raised it to 34.5 ([noise reduction study](https://arxiv.org/pdf/2310.11364)). The input was already quite clean, so this shows a changed sound, not lost notes. In another test, the same damage gave more word errors in singing than in speech for all speech tools tested ([SingVERSE](https://arxiv.org/html/2509.20969v1), read through a page summary). Sung words can be harder to recognise anyway, so this is a warning and not proof. Also, noisereduce was just as harsh on speech in the first study.

Our own case is stronger. We tried DPDFNet, a speech cleaner. On the first four **clean** hums, 24 to 48% of the time inside notes lost more than 6 dB, and in one hum up to 99% (`PLAN.md`, 27 December). A long hum is steady, like a machine, so the tool takes it for noise. No source we found tests any denoiser on humming.

**What to do for each problem:**

| Problem | First action | Evidence | Avoid |
|---|---|---|---|
| Steady noise (fan, rain, hiss) | Private copy with our simple filter. It learns the noise from the gaps between notes | Our check, with the vacuum only. The copy was not tested with rain or hiss | Speech denoisers, and tools that invent new sound |
| Clock and knocks | SwiftF0 pitch line in the private copy | Our check, too good because of 8 tries | Click removers. Ours failed on 25 December |
| Echo | First repair the "is it humming?" check. No repair for this is tested yet | YIN, an older pitch finder, fell from 91% to 63 to 78% in real rooms, and echo removal gave back only a little ([thesis 2013](https://zenodo.org/records/1181812/files/Hector-Parra-Master-Thesis-2013.pdf)) | Echo removal by default. With weak echo it could make things worse |
| Too loud (clipped) | No repair for the reader. Fix the "is it humming?" check (8 of 12 found). Repair for listening can come later | Our check: 61.7 after 2.3, clean 61.8. Standard repair methods are slow: many need 14 s or more for one second of sound in MATLAB ([survey](https://arxiv.org/pdf/2007.07663)) | Heavy declipping now |
| Quiet | Raise the volume for our models and for people | Reader code | Asking again only because it is quiet |
| Mains hum (50 or 60 Hz) | Remove a line only if it is equally strong in the pauses | Our reasoning, not tested | Fixed filters at 100, 150 or 200 Hz. A low male voice is there too |
| Other voices or music | Ask the person to go to a quieter place | SwiftF0 reports any sound with a pitch ([README](https://github.com/lars76/swift-f0)) | Trusting the pitch line |

If the noise is so loud that the reader itself fails, test one more step. Turn the pauses down, keep the sound near the harmonics of the voice, and mix some of the original back in. Mixing the original back is known to reduce damage in speech recognition ([Ochiai et al.](https://arxiv.org/pdf/2404.14860), abstract read). A different option is to build a simple tone from the SwiftF0 line. Then the reader only repeats what SwiftF0 heard, also its mistakes. Call that "SwiftF0's reading as sound", not "repaired audio".

**Tools that fit a laptop without a graphics card:**

| Tool | Licence | Speed and status |
|---|---|---|
| Our filter, `component1/clean.py` | Own code, known method | 0.15 s in our earlier check |
| [SwiftF0](https://github.com/lars76/swift-f0) | MIT, model included | About 180 times faster than real time on one core, says its author's [benchmark](https://github.com/lars76/pitch-benchmark/blob/main/BENCHMARK.md) |
| [RMVPE](https://github.com/Dream-High/RMVPE) | Apache-2.0 code. Licence of the model file not checked | About 14 times faster than real time, same benchmark. A second opinion |
| [noisereduce](https://github.com/timsainb/noisereduce) | MIT | Only with the pauses given as the noise example. Untested |
| [nara_wpe](https://github.com/fgnt/nara_wpe) (echo) | MIT, no model file | Made for speech. No singing test found |
| [WORLD](https://github.com/mmorise/World) (changes pitch) | BSD style | Already used in 2.x |
| Vocal echo removers | [One is GPL-3.0](https://huggingface.co/anvuew/dereverb_mel_band_roformer), [one is non-commercial](https://huggingface.co/Sucial/Dereverb-Echo_Mel_Band_Roformer) | No independent test found |

Time matters, because 2.3 already needs much longer than the recording itself. On our laptop one 10-second recording took 29 seconds, very likely on battery (`component1_v2/README.md`).

**Stop damage before it happens.** Browsers can change the sound during recording. Ask the browser to turn off noise suppression, automatic gain and echo cancelling. Then read `track.getSettings()` and save the real values, because a plain `false` is only a request ([MDN](https://developer.mozilla.org/en-US/docs/Web/API/MediaTrackConstraints/noiseSuppression)). Users have reported that long sung notes fade in the browser. One of them turned off two of the three settings and saw no clear change ([discussion, read through a page summary](https://groups.google.com/g/discuss-webrtc/c/PDZYMzAI-_Y)). We found no controlled test with humming, so do our own: the same hum with settings on and off.

## Repair a weak tune, but ask for a missing one

**Weak and shaky humming.** Most errors of untrained people are local. In a test where people copied four-note tunes, 92% of up and down steps were right, also for poor singers. But poor singers made large jumps too small ([Pfordresher and Brown 2007](https://www.acsu.buffalo.edu/~pqp/pdfs/Pfordresher&Brown_2007_MP.pdf)). Slow drift is small in short takes: about 11 cents in 50 seconds, where 100 cents is one semitone ([Mauch et al. 2014](https://webspace.eecs.qmul.ac.uk/s.e.dixon/pub/2014/JASA_136_1_401_1.pdf), abstract only). So work on single notes first, not on drift.

The best repair uses the other notes around a wrong note. On badly out-of-tune real singing, simple rounding gave the right note 58% of the time. BERT-APC, which looks at the musical context, gave 89% ([BERT-APC](https://arxiv.org/pdf/2511.20006)). Its songs had known scores, so a free hum is harder. Our 2.3 already does this kind of work for humming. It raised the score from 63.2 to 67.9 in its one test. On singing the same part did harm, so it is switched off there (`PLAN.md`). Three small ideas are left to test:

- Take the pitch from the steady middle of the note. In BERT-APC, a learned middle was close to the hand-marked pitch for 94% of notes, a plain average for 77%.
- Trust the first moments of a phrase less. Some untrained singers need some seconds to become stable ([Müller et al. 2009](https://www.audiolabs-erlangen.com/content/05_fau/professor/00_mueller/03_publications/2009_MuellerGroscheWiering_FolksongAnnotation_ISMIR.pdf)).
- If the model is not sure, leave the note alone.

We found no study that repairs breathy or shaky humming and tests it with real untrained people. Learn from real bad hums if possible. In one 2026 preprint, made-up errors did not help on real whistling, but real recordings did ([preprint](https://arxiv.org/pdf/2610.25371)).

**Too short.** In our Test H (24 recordings, an older version), the first 5 seconds kept the notes. But the **key agreed with the clean full recording in only 54%** of cases. With 3 seconds, 7 of 24 gave no music (`PLAN.md`). This used our own key finder, not the next component. No source gives a safe minimum length for a hum. Our starting guess is about 8 clear notes for the key and 8 to 10 seconds for the beat. The evidence is weak. Cut real hums to 3, 5, 8, 12 and 20 seconds and measure it.

**Unfinished.** If the voice is still loud at the very end, the recording was probably cut. This is a simple rule of ours, not a published result. It is much harder to know if a tune is musically finished. Even on written folk songs, a method without words missed about 42% of the phrase endings ([van Kranenburg and Karsdorp 2014](https://archives.ismir.net/ismir2014/paper/000347.pdf)). So show a small hint, and never invent an ending.

**Restarted.** We found no published tool that finds restarts in humming. The nearest one compares a recording with itself and allows a changed key. It found verse starts with a score of 0.87 to 0.95 in real untrained singing ([Müller and Grosche 2012](https://www.audiolabs-erlangen.com/content/05_fau/professor/00_mueller/03_publications/2012_MuellerGrosche_FolksongSegmentation_ITG.pdf)). A related method was good within 2 seconds but much weaker within 1 second ([Müller et al. 2009](https://www.audiolabs-erlangen.com/content/05_fau/professor/00_mueller/03_publications/2009_MuellerGroscheWiering_FolksongAnnotation_ISMIR.pdf)). That is too rough for a cut.

Our proposal: call a part a false start only if it is shorter, matches the beginning of the next part, and stops early. Then ask: "We heard two starts. Use the second one?" A repeated phrase can be real music, so do not remove it silently.

**Keep the length rule.** A dropped false start can be made silent in its place. This keeps the length, but it leaves a hole in the beat. A new part can replace an old part only if it fits the same time. If it does not fit, use a complete new take in place of the old one. Then "same length" means the same length as the new take.

**Reading like speech.** Our earlier test showed that read speech keeps almost no tune. The voice went the same way as the person's own singing in only 53% of steps, against 49% for a wrong song (`PLAN.md`, 12 people). So the app must not say that it found a tune in speech. It asks for a hum first. If the person cannot hum, it offers made-up tunes and says that the program made them. Occasional singers were more in tune on a syllable than with words ([Berkowska and Dalla Bella 2013](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2013.00714/pdf)). So say: "We heard words, but almost no tune. Can you hum it, or sing it on la?"

## Ask once in simple words, and always hand on our version

**When to ask.** First repair, then check, then ask. Quiet, clipped or noisy sound is not a reason to ask by itself. Ask only for one of these reasons: no voice, too little voice, no clear tune, or a repaired file that still fails the check.

The check must work without the true notes. One idea is to compare what the fixed reader hears in the repaired file with what SwiftF0 hears in the original. This is our idea and it is untested. Both tools can make the same mistake. Do not use general sound quality scores as the rule. For singing, their link with human opinion was weak: 0.33 for DNSMOS and 0.53 for SingMOS, where 1.0 is perfect ([SingMOS-Pro](https://arxiv.org/pdf/2510.01812)).

**How often to ask.** At most twice. This comes from advice for voice assistants, which says to stop after two failed tries ([Google](https://developers.google.com/assistant/conversation-design/errors.md)). It is older advice, and it is unverified whether that platform is still active. No study tells us how often people who hum will accept it. The second request must use other words and give new help. Always show a button "Skip, use what you have".

| Situation | What the app says | What goes to the next component |
|---|---|---|
| Repair worked | "We cleaned your recording and fixed some small parts. This is still based on your voice." | The repaired file |
| One weak part | "One small part was hard to hear. Can you hum just that part?" | The file with the new part, if it checks better. If not, the first repaired file |
| Much of it is weak | "Can you hum the whole tune once more?" | The better of the two repaired takes |
| Words, no tune | "Can you hum it, or sing it on la?" | The repaired hum |
| User says **"The tune is wrong"** | "Hum that part again, or listen to another version." | The new repaired version |
| User says **"The sound is not nice"** | "This changes what you hear. The next step still uses our cleaned copy." | The same file as before |
| Still no after two tries | "Thanks. We will work with the best version." | The best checked version |
| No voice at all | "We could not hear a voice. Check your microphone." | **Nothing.** There is nothing to repair |

For one part, play 2 to 3 seconds before it, count 3, 2, 1, and stop by itself at the end. Join only in a silent place. Studio guides give the same advice for joins ([Sound on Sound](https://www.soundonsound.com/techniques/vocal-comping-editing), unverified, seen only in a search summary).

**What to do when the user says no.** This keeps your decision of 28 December: one question with two answers. It protects both sides. The user can reject **any version**, but every version that can go on is a repaired one. Research supports giving a little control. In a study with 21 beginners, simple controls raised trust from 4.8 to 6.1 out of 7 ([Louie et al. 2020](https://youralien.github.io/files/cococo_chi2020_copy.pdf)). That tool made music. We found no study where people reject a repaired version of their own voice.

**Two honest limits of "always repaired".** First, a good recording may need almost no change. "Repaired" must mean "checked, and changed only where it helps". Extra changes only to look busy would do harm. Second, 2.3 today still hands on the recording as it is when it finds no clear tune and the user goes on anyway. That case breaks your new rule. The page must ask for a hum there, or offer a made-up tune.

**Tell the truth on the page.** Give two buttons, "Your recording" and "Our version", with the same loudness. List only the changes that really happened, such as "Removed background noise" or "Fixed 4 small parts". Also say: "The next step uses our version, not your first recording." Never say "You sang this wrong". In the study above, some beginners blamed themselves for bad results.

## Use real pairs for proof, made-up noise only for practice

We found no open set with quiet, clipped or noisy home singing together with a clean copy of the same take. So some damage must be made by a program. **Always write "made-up noise added to clean recordings".** Never write "real noisy recordings" for these files. Even real noise from a data set is made-up damage after we mix it with a voice.

| Dataset | Best use | Licence | Watch out |
|---|---|---|---|
| [Sung imitation set](https://zenodo.org/records/5001716), 34 people, 1,530 sung phrases | **New notes test.** The five target notes are in each file name | CC0 | Five-note phrases, so no key or beat test. We do not know if the people are untrained |
| [Queen Mary solo singing](https://figshare.com/articles/dataset/Media_Content_for_Analysis_of_Intonation_Trajectories_in_Solo_Singing_/1482221), 39 mostly amateur singers | **New test** with longer songs, also for key | CC BY 4.0 | The scores must be typed in by hand. The songs have their own rights |
| [SingBAP](https://zenodo.org/records/20744738), 14 people | **Real pairs**: phone, laptop and studio microphone at the same time | CC BY 4.0 | 9.1 GB. Made in a studio, so it shows the device and not a noisy home |
| [Tararira](https://zenodo.org/records/24750005), 10 untrained singers, 106 queries | Extra test of poor sound (8 kHz) with a known song | CC BY 4.0 | Already on our disk and used in an older test, so it is not a fresh set |
| [MIR-QBSH and IOACAS](https://www.music-ir.org/mirex/wiki/2021:Query_by_Singing/Humming) | Real people, poor sound, known tunes | **None found. Ask first** | MIR-QBSH has lists that look like real names. Do not share them |
| [CHAD hums](https://huggingface.co/datasets/amanteur/CHAD_hummings), 5,314 hums | Testing with many different hums | CC BY-NC 4.0 | Not for a commercial product. No written notes |
| [OpenSLR 28](https://www.openslr.org/28/) and [OK5](https://zenodo.org/records/18622201) | Room echo for made-up damage | Apache 2.0 and CC BY 4.0 | Mixed files are made-up damage |
| [DEMAND](https://zenodo.org/records/1227121) | Home and office noise for made-up damage | The page shows two licences. Follow the stricter one, CC BY-SA 3.0 | Asks you to share changed versions with the same licence |
| [PJS](https://sites.google.com/site/shinnosuketakamichi/research-topics/pjs_corpus) and [Song-speech](https://zenodo.org/records/10612357) | Reading against singing | CC BY-SA 4.0 and CC BY 4.0 | PJS has only one person. An earlier check found a stricter licence for Song-speech on another page (CC BY-NC). Follow the stricter one until this is clear |

**Do not use as fresh tests:** HumTrans, Vocadito and MTG-QBH. We already used them for training, choosing or testing. HumTrans is also CC BY-NC 4.0, so the current humming model is a problem for a paid app. The ESC-50 noise in today's check is non-commercial too. Replace it with DEMAND or [MUSAN](https://www.openslr.org/17/) (CC BY 4.0, use only the noise part). NUS-48E is for research only.

These sets were not downloaded for the search. "Available" means that the page or the first bytes answered on 28 December 2026.

**The pass rule to write down before building:**

1. **Compare four things on the same recording:** the raw bad file, 2.3 today, the new method, and the clean recording through 2.3.
2. **Notes:** use the next component's reader without any change. "As good as clean" must have a number. We propose at most 3 points below the clean result, with the whole 95% range above minus 3. Without such a limit, "no difference seen" proves nothing.
3. **Key and beat:** the next component returns empty values for key, speed and beat (`src/melody_understanding/pipeline.py`). Pick one fixed open tool as a stand-in, use it only for measuring, and say so. Do not write that "the next component finds the right key". Beat from a voice alone is hard: the best scores in one study were between 0.58 and 0.91, mostly on professional songs ([Deng et al. 2024](https://arxiv.org/pdf/2503.10086)).
4. **No harm:** clean hums must stay as good as before.
5. **Several noise levels:** 20, 10, 5 and 0 dB. Keep each person wholly in practice or wholly in test, and look at the test only once.
6. **People:** this needs ethics approval first. With 12 listeners who make a clear choice, 10 must pick the same version (our calculation). Five or fewer people can only find faults. They cannot prove what people like.

## What we may call new

**Do not call these new:** noise filters, echo removal, pitch correction, a private copy for the model, choosing meant notes from context, recording one part again, joining takes, or putting these steps together. Changing the input for a fixed model is also known. A 2021 paper trained speech cleaning for a speech recogniser that could not be changed ([Sawata et al.](https://arxiv.org/abs/2110.05968), abstract read). A 2013 thesis removed echo before unchanged pitch finders on singing ([thesis](https://zenodo.org/records/1181812/files/Hector-Parra-Master-Thesis-2013.pdf)). It scored the pitch line, not the notes.

**What may be a fair contribution, if the tests support it,** is an answer to this question: *Which repairs help a fixed note reader read hums better, when do they harm, and should we clean the file or only our own hearing?* Our first check points to the second choice. That is useful and a little surprising, but it is only a first look.

**Safe words for the paper:** "In our limited search we did not find a study that repairs solo humming and scores it with a fixed, unchanged note reader." Do not write "first" or "nobody". The search did not cover patents, theses in general, or work in other languages.

## What is still not known

- **From inside notes to the final file.** Better inside notes were seen. A better hand-over file from the private copy was not tested.
- **Real bad recordings.** All damage in our check was made by a program, and each noise had one level only.
- **Singing.** The SwiftF0 test on singing was not finished.
- **Clipping, mains hum and real low volume** with this reader. Our check covers simple made-up clipping and volume only.
- **All limits in this report** (8 notes, 8 to 10 seconds, two tries, 3 points) are starting guesses.
- **Law.** Repairing a voice with AI may need a label in the EU. The exact dates are unverified, and the law in your country was not checked.

## Conclusion

The question changes from "How do we clean the recording?" to "How do we hear the tune well enough to make small, safe edits?". This is a better place to work. A mistake in the private copy can be checked and dropped. A mistake in the hand-over file goes to everyone after us.

So the first build is small. Write the pass rule first. Then add the private copy and the SwiftF0 pitch line, and repair the humming check for the vacuum and the echo. Run the same 12 hums through to the hand-over file, but only as practice, because they were already used to compare settings. Only after that, open the new test sets, once. If the hand-over file does not improve, the private copy is not the answer, and asking for a short new hum becomes the main tool.
