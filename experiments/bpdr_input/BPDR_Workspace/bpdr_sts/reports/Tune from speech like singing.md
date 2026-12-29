# Ask for the missing tune, don't guess

When a person half-speaks a song, the parts that are plain speech hold almost none of the tune. So the component should not guess the tune there. It should find those parts, ask the person for a short hum or "la la la" of only that part, and put the pitch of that hum under the first recording. The result is still one sound file. This is a good candidate to build and test, but it is not proven. The hardest rival is very simple: ask the person to hum the whole tune again. If humming only the unclear parts does not beat that, use the whole hum. Most steps of this idea already exist. A 2013 system from Japan already puts a hummed pitch into an earlier sung recording. The flow alone is therefore a weak novelty claim. Two things look open in our search: finding "no tune here" without knowing the song, and measuring with real untrained people whether a partial hum is better than a full one. No dataset we found has real half-spoken singing with marks showing where the tune is lost, so new recordings are needed before anyone can say the method works.

## Fully read speech keeps almost none of the tune

We tested this ourselves with [NUS-48E](https://huggingface.co/datasets/guey-khala-mari/NUS-48E), a set where 12 people both read and sang the same songs. We looked at the steps between neighbouring vowels and asked: does the voice go up or down in the same direction? The **95% interval** is the range where the true value probably lies.

| Compared with the person's own singing | Same direction |
|---|---|
| The same person reading the same song | **53.3%** (95% interval 51.0 to 55.5) |
| Reading compared with the wrong song | 49.3% |
| Another person singing the same song | **93.0%** |

Reading is only a little better than the wrong song. A model cannot reliably recover information that is almost absent. It can only invent a likely tune. **This test covers fully read speech only. Half-sung voices were not tested**, and they may keep more of the tune.

Speech-like singing is a different problem from inaccurate singing. People who sang pop songs from memory got about 59% of the steps right, but the up or down direction right about 80% of the time ([CubyHum](https://archives.ismir.net/ismir2002/paper/000024.pdf)). Untrained and experienced singers did not differ on direction. So the up-and-down shape is useful for them. Do not use that 80% for spoken parts, because there the voice may rise and fall for speech reasons.

This is why "ask nothing" has a limit. BERT-APC is a recent method that guesses the intended notes of off-key singing from the musical context, with no reference song ([Kim et al.](https://arxiv.org/pdf/2511.20006)). It is a fair rival when a tune is present but wrong. The work we opened on intended melody does not say it handles parts that are plain speech.

## The three rivals, and what we recommend

| | Ask nothing | Hum the whole tune again | Hum only the unclear parts |
|---|---|---|---|
| What the user does | One recording | Two full recordings | One recording and one or two short hums |
| Best when | The tune is there, but some notes are off | Much of the take is unclear, or the tune is short | Most of the take is clear and one or two parts are not |
| Main strength | No extra effort | No need to find the weak parts. The whole tune comes from one take | Keeps the good parts. Less to sing |
| Main weakness | Must invent the tune in spoken parts | The person may lose good parts, or get tired | Needs three things to work: finding, matching and joining |
| Evidence | Tested on off-key singing, not on speech-like singing | No test found for this case | No test found for this case |
| Role | Baseline | **Hard rival and safe fallback** | **Candidate to test** |

The strengths and weaknesses are our judgement, not measured results. A **baseline** is the simple result that a new method must beat.

The whole hum can be used in two ways. If the hum itself is the sound file, it needs no joining, but the words are lost. If its pitch goes under the first take, the words stay, but the whole hum must be matched to the words. That is the same matching problem as in the partial hum, only longer. Decide which version is the rival before testing. We suggest the version that keeps the words, so the two methods give the same kind of file. Report the hum alone beside it.

**Recommendation.** Build the partial hum, but always keep the whole hum as a fallback. Use this rule: no unclear part, ask nothing. One or two unclear parts, ask for those. More than two parts, or about half the take unclear, ask for the whole tune. These limits are starting guesses to tune on practice recordings. Set the stop rule before testing: **keep the partial hum only if it gives more right notes, or if it takes less effort and is not worse by more than a small margin fixed in advance.** If the result is unclear, use the whole hum. A small pilot may not settle this.

There is one reason to expect that a hum helps more than "sing it again". In a speech recognition study with 15 people, saying the wrong words again was only 35% accurate. Changing the type of input, such as spelling or typing, reached 75 to 87% ([Suhm et al.](https://isl.iar.kit.edu/pdf/Suhm2001.pdf)). A hum is also a change of input, because it removes the words. This is only a comparison with speech. We found no work that shows this for tunes.

## Pitch steadiness is the best first clue

Some terms first. A **semitone** is the step between two neighbouring piano keys, and it equals 100 **cents**. A **pitch curve** is the height of the voice over time. A voice is **voiced** when the vocal cords vibrate, as in vowels.

**What to measure.** The best small starting point asks two questions: how much of the time is voiced, and how much of it stays inside a steady note. Sarasola and colleagues counted a steady note when pitch stayed within 100 cents for at least 150 ms. On a second dataset their **F-score** (a 0 to 1 score that counts both misses and false alarms) was **0.92 for singing and 0.91 for speech** ([Sarasola et al. 2019](https://www.mdpi.com/2076-3417/9/15/3140/pdf)). But those scores are for whole voice segments of about 2 to 4 seconds, and for clear speech against clear singing. They are not scores for half-sung voices.

A second measure is how much the pitch slides inside each syllable. Listeners rated 48 spoken phrases, and flatter syllables sounded more like song (correlation -0.40) ([Tierney et al. 2018](https://eprints.bbk.ac.uk/id/eprint/22104/3/22104.pdf)). A third is agreement: run two note finders and see if they give the same notes. This idea comes from work on pitch curves, of which we read only the abstract ([Rosenzweig et al. 2021](https://www.uni-potsdam.de/fileadmin/projects/soundscapelab/PapersMusic/2021/2021_RosenzweigSM_GVM_ICASSP.pdf)).

**How long to listen.** Very short windows are weak. In one study, pitch movement passed 80% only above 1 second, and pitch and sound colour together passed 90% at 2 seconds ([Ohishi et al. 2005](https://www.isca-archive.org/interspeech_2005/ohishi05_interspeech.pdf)). So look at 2 seconds of sound, and move forward 0.5 seconds each time.

**Four traps.** First, voicing confidence is not tune confidence. The common tool pYIN reports the chance that a frame is voiced ([librosa](https://github.com/librosa/librosa/blob/main/librosa/core/pitch.py)), and clear speech is voiced too. Second, a note finder may report notes even in speech. Third, a flat, one-note voice looks steady but may hold no tune. Give it its own label, because a real tune can also repeat one note. Fourth, noise and low volume break pitch tracking, so check them first.

**Proposed finder (our design, not tested).** Compute the pitch curve every 10 ms. Smooth it. Split it into syllable-like units where the loudness dips. Every 0.5 seconds, combine the three measures into one "tune strength" score. Join weak windows into regions of at least 1 second, so the page marks a few places and does not flicker. Use three answers: clear, unclear, not sure. Do not call it a yes or no fact.

**Proposed joining (our design, not tested).** The hum should cover 1 to 2 seconds before and after the gap. This overlap shows whether the hum has the same key and speed as the first take. The steps are:

1. In the first take, find the syllable centres. In the hum, find the note starts.
2. If the counts match, pair them one by one.
3. If not, use **DTW** (dynamic time warping, which stretches one recording in time to fit another). Compare loudness, not sound colour, because a hum has no words to match. The commercial tool VocAlign also matches by energy patterns ([manual](https://www.synchroarts.com/manuals/legacy/VocALignProject3.3/Standalone/Manual/A_What_is_Vocalign.htm)).
4. If the hum is one octave away, move it. If it is in another key, play the result to the user before using it.
5. If the match is poor, ask again or go to the whole hum. Do not guess.
6. Use a **vocoder** (a tool that rebuilds a voice with a new pitch) to put the hummed pitch under the original words. Start and end at a breath or silence.

One problem remains. Spoken syllables are often shorter than sung notes. If the words must be stretched, the length of the file changes. Speech-to-singing work does stretch speech to fit the melody ([Parekh et al. 2020](https://arxiv.org/pdf/2002.06595)). The project rule is that the output keeps the length and timing of the recording. So keep the original timing by default. The cost is that some hummed notes must be squeezed into short syllables. Stretching would need a change to that rule.

Only the final sound file leaves the component. The notes and scores used inside are private helpers. Notes, key, beat and chords stay with the other components.

All of these steps are light methods and none needs a large model. But **we have not measured the speed on the laptop**. Check licences too: the note finder GAME has open code, but its trained files are for non-commercial use only ([GAME release](https://github.com/openvpi/GAME/releases/tag/v1.0.0)).

## One plain question at a time suits non-musicians

**Ask for "la la la" or a hum, not better singing.** In a study of 50 occasional singers with familiar songs, people made about 4.0 wrong steps with words and 3.0 with "la" at their own speed ([Berkowska and Dalla Bella 2013](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2013.00714/pdf)). When people copy a tune they have just heard, removing words does not clearly help ([Mantell and Pfordresher 2013](https://www.acsu.buffalo.edu/~pqp/pdfs/Mantell&Pfordresher_2013_cognition.pdf)). We found no direct comparison of humming and "la", so allow both.

**Proposed page flow:**

1. "Record your tune. It does not have to be good. La la la is fine."
2. Play it back. Ask: "Is this your tune?" The buttons are *Yes*, *Almost* and *No*.
3. Mark one part with a soft colour, not red. Say: "I could not hear this bit clearly. Can you hum just this bit?"
4. Play the 2 to 4 seconds before it. Show 3-2-1. Then stop all sound and record.
5. Play the joined result. Offer *Use this*, *Go back* and *Keep it as it was*.
6. After one failed retry, change the method. Offer the whole hum, a slower try, or a choice of versions.

**Hum first or choose first?** Choosing between versions is attractive, because hearing is often better than singing. Poor singers were as good as others at telling notes apart ([Pfordresher and Brown 2007](https://www.acsu.buffalo.edu/~pqp/pdfs/Pfordresher&Brown_2007_MP.pdf)). But a choice only helps if the right answer is in the list. In the speech study, choosing from a list worked only 24% of the time, because the right word was usually not there ([Suhm et al.](https://isl.iar.kit.edu/pdf/Suhm2001.pdf)). When a part has no tune, we have nothing to build good choices from. **So hum first. Offer choices only after a hum**, for example when it can be read in two ways.

**Mark a part only when quite sure.** In the speech study by [Suhm et al.](https://isl.iar.kit.edu/pdf/Suhm2001.pdf), marking likely errors with 89% accuracy did not save time. It was a little slower, but that difference was not significant. A wrong request wastes the user's time. So count needless requests, not only missed parts.

**Use kind words and take the blame.** In a study of a music tool for beginners, people blamed themselves when results were bad ([Louie et al. 2020](https://youralien.github.io/files/cococo_chi2020_copy.pdf)). Do not show a score. Do not say "wrong note", "pitch" or "key". Say "this bit", "higher", "lower" and "slower".

## Known steps are old; the open question is evidence

**Closest earlier work.** Cite these first and compare with them directly.

| Earlier work | What it already does | What is different |
|---|---|---|
| [VocaRefiner 2013](https://staff.aist.go.jp/m.goto/PAPER/SMC2013nakano.pdf) and its [patent](https://patents.google.com/patent/US9595256B2/en) | Re-record a part. Take pitch from a hum and voice from an earlier take | The user finds the bad part. It needs a known song with timed lyrics |
| [Huawei karaoke patent](https://patents.google.com/patent/CN103165119B/zh) (filed 2013) | The system marks low-scoring lines, goes back, and lets the user replace them | "Weak" means far from the original singer, so it needs a known song |
| [Amazon patent](https://patents.google.com/patent/US10922484B1/en) (2018) | Describes finding bad parts of a spoken recording, asking for them again, checking and joining them. Its legal claims are narrower | Speech with a known script. No tune |
| [Narration Coach 2015](http://vis.berkeley.edu/papers/narrationcoach/narrationcoach.pdf) | Shows problem lines, records only those again, joins them | Speech with a known script. No tune |
| [Speech plus melody 2020](https://arxiv.org/pdf/2002.06595) | Turns speech into singing with a melody from a hum or a singer | One melody for the whole input. No search for unclear parts |
| [Active melody work 2024](https://arxiv.org/pdf/2402.07599) | Asks a person about the moments where the model is least sure | The person labels pitch in finished songs. The tune is already there |

**Do not claim as new:** joining a hum to a sung recording, recording only one part again, marking weak parts, choosing between versions, telling speech from singing, turning speech into song with a hum, or simply joining these steps together. Never write "first" or "nobody has done this".

**What may be new, if tests support it:**

- A method that finds parts with no clear tune, without knowing the song, checked against marks from real listeners on real untrained singers.
- A measured answer to "is a partial hum better than a whole hum?" for people who sing like speech.
- A small shared set of half-spoken singing with time marks, if a wider search still finds none and people agree to share.

The second is the most useful, because any clear answer is a result, even if the whole hum wins. A safe wording for the paper is: "Earlier systems let users replace the pitch of a sung passage with a hummed one (VocaRefiner), and mark low-scoring lines against a reference song (CN103165119B). In our search we did not find a system that locates passages without a clear tune when no reference song is available, and asks for a hum of only those passages."

**Real data that can test parts of it:**

| Dataset | Use it for | Limit |
|---|---|---|
| [Ozaki et al.](https://osf.io/mzxc8/), 75 people | First choice. Same person sings and recites the same words | Clear song and clear recitation, not half-spoken. OSF says CC BY-NC, but [Zenodo](https://zenodo.org/records/10612357) says CC BY. Follow the stricter one |
| [NUS-48E](https://huggingface.co/datasets/guey-khala-mari/NUS-48E), 12 people | Cheapest first check, because we already use it. Same person reads and sings the same songs | Clear reading and clear singing only. Research use only |
| [CoVox](https://osf.io/cgexn/), 22 singers | Clean check of sung against spoken | Trained women. Edited clips may not be shared |
| [MTG-QBH](https://zenodo.org/records/1290712), 17 people | False alarms: does the finder mark weak but real singing? | No note labels seen |
| [M3](https://zenodo.org/records/8332078), beginners | Real beginners with times of their mistakes | Indian art music. A wrong note is not a missing tune |
| [MAVC100](https://zenodo.org/records/6191248) | Side check on finding the time of a change | Background music. Not half-spoken |

The best match in idea is Gerhard's corpus, which has 100 clips made "between singing and speaking" and rated by listeners from 1 to 5 ([thesis](https://www2.cs.uregina.ca/~gerhard/publications/dbg-final-thesis.pdf)). Its web address no longer works, so write to the author. **Cutting speech and singing together is artificial. Use it only to check that the code runs, never as proof.**

**The test that decides.** Get ethics approval first. Then do it in two parts.

*Part 1, the finder.* Record untrained people singing in their own way. Do not ask them to fake bad singing. Two or more listeners mark where they hear no clear tune. Compare the finder with simple rules, such as "always clear" and "voiced share only". Keep each singer wholly in practice or wholly in test.

*Part 2, the three rivals.* Teach each person short tunes by listening, so the right answer is known. Score the untouched first take (ask nothing). Then the same person tries the partial hum and the whole hum, on different tunes and in balanced order, with the same time limit. Choose one main number before starting: the share of notes with the right step from the note before. Also record the time, the number of tries and the needless requests. Add a context-guessing method as a stronger "ask nothing" rival if one can be run.

With 12 people, a paired test can show only a large effect (about 0.89 standard deviations, by our calculation). Call it a pilot. If there is no clear difference, do not say the methods are equal. Look for people who really sing like speech, because a random group of 12 may include only one or two.

## What was not verified

- **The method itself.** Nothing in the proposed finder or joining method has been built or run on our audio.
- **Half-sung voices.** Our 53.3% result is for read speech only. How much tune a half-sung voice keeps is unknown.
- **Partial against whole hum.** We found no study that compares them.
- **Hum matched to words.** We found no accuracy figure and no open test set for this. The key and speed of a returned hum are also unknown.
- **Sound quality.** We do not know if a vocoder makes half-spoken words sound natural with a sung pitch.
- **Laptop speed.** Not measured.
- **Choosing by ear.** No study found asks people to pick the right version of a tune they have just made up.
- **Novelty.** Eight papers that cite VocaRefiner were not read. The main patent databases and the ACM and IEEE search pages were not searched directly. Read those eight papers before making a strong claim.
- **Patents.** We read some passages only. Nobody checked their legal status.
- **Papers read in part.** For BERT-APC and Rosenzweig, only the abstract was read. For several others, only the relevant passages were read.
- **Datasets.** Apart from NUS-48E, none of the sets in the dataset table was downloaded for this review. We do not know if their singers ever drift into speech.
- **Page details.** The best replay length, countdown, wording and number of retries are design guesses.

## Conclusion

The problem changes once we accept that a spoken part has a missing tune, not a hidden one. A stronger model cannot fix missing information, but a few seconds from the singer might. The hard work is then not the hum. It is knowing when to ask, and showing that asking for less is really better.

So the next step is small. Run the finder on NUS-48E, then on the Ozaki recordings and MTG-QBH. If it cannot separate song from recitation, or if it marks real but weak singing, stop there and offer the whole hum. If it can, collect a few real half-spoken recordings before building the full page.
