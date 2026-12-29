# Algorithms for local tune presence, and for joining a hummed fragment into an earlier take

Evidence tags: **[OPENED]** = I read the source text or queried the repository directly. **[ABSTRACT]** = I read only the abstract. **[SEARCH]** = seen only in search results, not checked. Licences marked [OPENED] come from the GitHub/PyPI API on 27 Dec 2026. Nothing below was run or tested on our own audio.

## Q1. Speech versus singing discrimination: features, models, short windows, intermediate voices

### Takeaway
The best small, CPU-friendly starting point is "proportion of voiced frames + proportion of frames inside a stable note" (Sarasola et al. 2019). It matched an MFCC model on a second dataset. Pitch features need about 1 second or more. Published systems decide between two classes, mostly on clear speech versus clear singing; rap and blues are known failure cases.

### Cited Findings
**Window length**
- Ten human listeners exceeded 70% correct at 300 ms, and about one second was enough for them. **[OPENED]** — [Ohishi et al. 2005](https://www.isca-archive.org/interspeech_2005/ohishi05_interspeech.pdf)
- Machine results in the same paper: MFCC alone gave about 65% at 300 ms and 81.8% at 2 s. Delta-F0 alone gave over 80% above 1 s. Both combined gave over 90% at 2 s. MFCC was better below 1 s and F0 better above 1 s. The corpus was 75 Japanese speakers, sung versus read lyrics; the MFCC test trained on 25 speakers and tested on 50. Settings: F0 every 10 ms with a 100 ms median filter. **[OPENED]** — [Ohishi et al. 2005](https://www.isca-archive.org/interspeech_2005/ohishi05_interspeech.pdf)
- A neural speech detector trained to reject singing improved steadily as the input chunk grew from 0.05 s to 2 s; the authors chose 2 s. **[OPENED]** — [SR-SAD, 2025](https://arxiv.org/pdf/2512.09713)

**Sarasola et al. 2019: two pitch-derived features** **[OPENED]** — [Applied Sciences 9(15):3140](https://www.mdpi.com/2076-3417/9/15/3140/pdf)
- Method: voice activity detection; F0; smooth out vibrato by averaging the curves through local maxima and minima; search for sub-sequences that stay within a pitch range R for at least length L. Features per segment: PV (proportion voiced) and PN (percentage of pitch labelled as note). Classifier: SVM.
- Settings used: R = 100 cents, L = 150 ms, 4 steps per semitone. Best region was L = 100-200 ms and R = 100-150 cents. Minimum length mattered more than range.
- F-scores. Trained on Bertsolaritza (Basque improvised singing, 59 h); NUS is a different dataset used only for testing:

| Method | Singing, Basque | Singing, NUS | Speech, Basque | Speech, NUS |
|---|---|---|---|---|
| Delta-F0 GMM | 0.90 | 0.76 | 0.68 | 0.75 |
| DFT of F0 | 0.88 | 0.76 | 0.63 | 0.73 |
| MFCC GMM | 0.98 | 0.92 | 0.93 | 0.90 |
| Notes from Tony | 0.94 | 0.88 | 0.80 | 0.85 |
| Proposed (PV + PN) | 0.97 | 0.92 | 0.90 | 0.91 |

- These are scores per voice segment, not per 0.5-2 s window. Mean segment lengths were 5.03 s (sung) and 2.30 s (spoken) in Basque, 3.83 s and 1.92 s in NUS.
- The authors warn that Tony, a singing note tracker, is likely biased towards "singing" because it looks for notes in everything.
- Classifying the whole database took under 4 minutes on a Xeon CPU; it is unclear whether that includes voice detection and F0 extraction. The Basque database cannot be redistributed. The article is CC BY; I saw no code link.

**Spectro-temporal modulation (STM)**
- Albouy et al. 2024: an SVM on STM patterns alone, tested on societies not used in training, reached 84.5% (SD 10.4) for song versus speech; 369 people, 21 societies. STM beat a broad set of other acoustic variables, and adding 98 of them did not help. MATLAB code and data are on OSF. **[OPENED, via Europe PMC]** — [Nature Communications](https://www.nature.com/articles/s41467-024-49040-3)
- A related STM classifier (speech / music / environment, not solo singing) reached ROC-AUC 0.988, against 0.990-0.995 for pretrained audio networks. It averages 4-second chunks. **[OPENED]** — [Chang et al. 2025](https://arxiv.org/pdf/2505.23509)

**Small neural model**
- SR-SAD-LC: GRU on 80-band log-mel, 335 K parameters, 15.6 M MACs, reported speed factor 275 on a server Xeon with 2 s chunks. The larger SR-SAD had AUC 0.919 for speech detection in mixed audio and 0.979 accuracy at calling singing "not speech" on MoisesDB. **[OPENED]** — [SR-SAD](https://arxiv.org/pdf/2512.09713)
- All networks tested there lost accuracy on rap and blues. Rap had been removed from the training data. **[OPENED]** — [SR-SAD](https://arxiv.org/pdf/2512.09713)

**Intermediate voices**
- Gerhard's 2003 thesis is the closest early work. It built 17 features on 326 talking and 273 singing files, with 100 further solicited in-between clips, and collected listener ratings from 1 (pure speech) to 5 (pure singing). The top single features scored about 0.80 correct on held-out splits; he names two vibrato features and F0-segment repetition as the best three. No single feature reproduced human ratings of in-between clips (best mean distance 0.41 on a 0-2 scale). He calls these results preliminary. **[OPENED]** — [Gerhard thesis](https://summit.sfu.ca/_flysystem/fedora/sfu_migrate/7527/b31547230.pdf)
- Feugère et al. 2015: two pitch features separated speech, chanting and singing well, but not recitation, storytelling and talking from each other. **[SEARCH; both PDF downloads failed]** — [HAL record](https://hal.archives-ouvertes.fr/hal-02113080)
- Thompson 2014 uses the distribution of pitch deviations with a maximum-likelihood classifier and claims to beat earlier work on real audio. **[SEARCH; page refused access]** — [MIT Lincoln Laboratory](https://www.ll.mit.edu/r-d/publications/discrimination-between-singing-and-speech-real-world-audio)
- Schuller et al. 2004 report 99.2%, on only nine performers. **[SEARCH]** — [TUM record](https://portal.fis.tum.de/en/publications/discrimination-of-speech-and-monophonic-singing-in-continuous-aud/)
- Infant-directed voice: Hilton et al. 2022 classify infant- versus adult-directed at AUC 92% (speech) and 78% (song). This is not speech versus song. Its open corpus (1,615 recordings, 410 voices) is the one Albouy drew on (369 people). **[SEARCH]** — [Hilton et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10101735)

**Self-supervised embeddings**
- HuBERT / wav2vec2 embeddings with an SVM reached about 95% on singing phonation modes (sustained vowels). This is a different task. **[SEARCH]** — [voice2mode](https://arxiv.org/abs/2602.13928)

### Inferences
- A decision every 0.5 s is reasonable as a *step*, but the evidence supports looking at 1-2 s of context each time. A stand-alone 0.5 s pitch-based decision is weakly supported.
- MFCC or neural "singing versus speech" models judge voice quality as well as tune. Someone could use a singing-like tone with no clear melody, or a plain tone with a clear one. For our purpose, note-based features fit the question better.
- Vibrato should not be a required cue: untrained singers may have little.

### Gaps
- No paper found reports accuracy per 0.5-2 s window for *untrained singers whose tune comes and goes within one take*.
- No tested result found for Sprechgesang, poetry or chant with a modern model.
- No speech-versus-singing accuracy found for self-supervised embeddings.

## Q2. The speech-to-song continuum: which measures predict that listeners hear a tune?

### Takeaway
The best supported local measure is how flat the pitch is *inside each syllable*. A regular beat also correlates. Fit to a musical key is weaker and failed its causal test.

### Cited Findings
- Tierney, Patel and Breen 2018 had listeners rate 48 spoken phrases for song-likeness. Before repetition, higher ratings went with flatter within-syllable pitch (r = -0.40) and lower beat variability (r = -0.42). Key fit was only marginal (r = 0.28, p < 0.1). **[OPENED]** — [accepted manuscript](https://eprints.bbk.ac.uk/id/eprint/22104/3/22104.pdf)
- Exact features there: slope = absolute linear-regression slope of each syllable's pitch in semitones per second (Praat, 10 ms); beat variability = standard deviation of inter-beat intervals from the Ellis 2007 tracker (could not be computed for 7 of the shortest phrases); melodic structure = Temperley's Bayesian key model on each syllable's median pitch. **[OPENED]** — [Tierney et al.](https://eprints.bbk.ac.uk/id/eprint/22104/3/22104.pdf)
- Average duration-normalised slope was 0.29 for phrases that turn into song and 0.77 for control phrases. The published glissando threshold for speech (Mertens and others) is 0.32. **[OPENED]** — [Tierney et al.](https://eprints.bbk.ac.uk/id/eprint/22104/3/22104.pdf)
- Causal tests: flattening the slope changed ratings, but the direct effect on the song-like phrases was marginal (p = 0.07) and control phrases did not benefit. Changing key fit, or syllable timing, had no significant effect. **[OPENED]** — [Tierney et al.](https://eprints.bbk.ac.uk/id/eprint/22104/3/22104.pdf)
- Ozaki et al. 2024 (75 collaborators, 55 languages): song versus speech had higher pitch (Cohen's D = 1.6), slower rate (D = 1.6) and more stable pitch (D = 0.7). Pitch interval size and brightness were equivalent. Pitch height, rate and stability changed steadily from spoken description, through recited lyrics and song, to instrument. **[OPENED]** — [Science Advances](https://research.gold.ac.uk/36542/1/Ozaki_2024.pdf)
- Its stability measure is the negative absolute rate of F0 change, in cents per second. Main analyses used the first 20 s of each recording, not short windows. Fully automatic pYIN lowered some effects because of pitch errors. **[OPENED]** — [Science Advances](https://research.gold.ac.uk/36542/1/Ozaki_2024.pdf)
- Analysis code is MIT. **[OPENED: licence only]** — [song-speech-analysis](https://github.com/comp-music-lab/song-speech-analysis)
- Marjieh et al. 2024 treat the choice as Bayesian inference between a song model and a speech model, but their experiment is text only: duplicated *written* sentences look more like lyrics. **[ABSTRACT plus parts]** — [arXiv 2402.06992](https://arxiv.org/pdf/2402.06992)

### Inferences
- Pitch interval size should not be used as a tune cue: Ozaki found it equivalent.
- Pitch height separates song and speech strongly on average, but needs a baseline for each person, so it is unsafe on one take.
- A continuous "tune strength" score fits the evidence better than a yes/no label.
- Repetition makes some spoken phrases sound more musical ([Tierney et al.](https://eprints.bbk.ac.uk/id/eprint/22104/3/22104.pdf), audio). If listeners replay clips when labelling, their labels may drift. Fix the number of plays.

### Gaps
- No study found that asks listeners to mark *where* in a take they hear a tune. All ratings above are per phrase or per clip.
- The Mertens stylisation tool (Prosogram) and its licence were not checked.

## Q3. Confidence and uncertainty of pitch and notes per segment

### Takeaway
Ready-made confidence values mostly say "a pitch exists here", not "a melody exists here". Clear speech is voiced, so voicing confidence alone cannot solve this problem. I found no published calibrated, per-note confidence for singing.

### Cited Findings
- `librosa.pyin` returns F0, a voiced flag and `voiced_prob`, "the probability that a frame is voiced". librosa is ISC licensed. **[OPENED]** — [librosa source](https://github.com/librosa/librosa/blob/main/librosa/core/pitch.py)
- PESTO returns pitch, confidence and activations, and runs on CPU by default. Its README claims about 12 times faster than real time at 10 ms steps. LGPL-3.0. **[OPENED]** — [PESTO](https://github.com/SonyCSLParis/pesto)
- CREPE is MIT; PESTO's authors report it as far slower (12 minutes against 13 seconds for one file). **[OPENED]** — [CREPE](https://github.com/marl/crepe), [PESTO](https://github.com/SonyCSLParis/pesto)
- Rosenzweig et al. 2021 propose three F0 reliability indicators built from agreement between several F0 algorithms on solo singing, with no reference needed. **[ABSTRACT]** — [ICASSP 2021](https://www.uni-potsdam.de/fileadmin/projects/soundscapelab/PapersMusic/2021/2021_RosenzweigSM_GVM_ICASSP.pdf)
- Evidential melody estimation gives data uncertainty and model uncertainty in one pass. Model uncertainty was the better guide for choosing which data to label. Code is public but **no licence is declared**. **[OPENED]** — [paper](https://arxiv.org/pdf/2509.17375), [code](https://github.com/AayushJaiswal01/melody-extraction-evidential)
- GAME (singing to notes) has adjustable thresholds for note boundaries and note presence. Presence comes from pitch-bin activations, not a separate head. Weights were trained on about 32 h of private labelled singing. The small ONNX download is 45 MB. **Licence split: the code is MIT, but the v1.0.0 release states the model files are CC BY-NC-SA 4.0 (non-commercial, share-alike).** **[OPENED]** — [GAME](https://github.com/openvpi/GAME), [algorithm notes](https://github.com/openvpi/GAME/blob/main/ALGORITHMS.md), [release with weight licence](https://github.com/openvpi/GAME/releases/tag/v1.0.0)
- ROSVOT (singing transcription) code is MIT; terms of its weights not checked. **[OPENED: licence only]** — [ROSVOT](https://github.com/RickyL-2000/ROSVOT)
- A piano transcription paper compared softmax confidence with accuracy and found miscalibration in some states. **[SEARCH]** — [arXiv 2010.01104](https://arxiv.org/pdf/2010.01104)

### Inferences
- GAME may still output notes on speech-like singing, as Sarasola warned for Tony. Its note count should not be read as proof of a tune until tested on speech.
- A cheap confidence without training: run two note or pitch trackers and measure agreement per window. This extends the Rosenzweig idea from F0 to notes; I did not find it tested for tune presence.
- Split conformal prediction could give a stated error rate on top of any score, but needs a labelled calibration set of similar singers, and neighbouring windows of one take are not independent. Calibrate per take or per singer.

### Gaps
- One targeted search each for conformal and calibrated note transcription found nothing for singing. That is weak evidence of absence, not proof.

## Q4. Reference-free measures of singability, melodicness, in-tuneness or quality, local in time

### Takeaway
Reference-free singing quality measures exist, but they work on whole songs and rank good against poor singers. I found no ready model that outputs "how melodic is this second".

### Cited Findings
- Gupta, Li and Wang 2019 use a pitch histogram folded into one octave, 120 bins of 10 cents. Measures: kurtosis and skew; peak bandwidth (3 dB width of peaks); peak concentration; and autocorrelation energy ratio (share of energy above a 4 Hz cut-off in the Fourier transform of the histogram's autocorrelation). Data: 4 songs, 100 singers each, from DAMP. **[OPENED]** — [TASLP PDF](https://smcnus.comp.nus.edu.sg/archive/pdf/2019-2021/2019_Chitra_TASLP_08871113.pdf)
- The Spearman correlation of 0.71 with human ranking needs the *fusion* with measures comparing many singers of the same song, which we do not have. **[OPENED]** — [TASLP PDF](https://smcnus.comp.nus.edu.sg/archive/pdf/2019-2021/2019_Chitra_TASLP_08871113.pdf)
- Nakano et al. 2006 reached 83.5% for good/poor singing using semitone-grid fit and vibrato. Gupta notes the flaw: singing one note throughout scores as good. **[OPENED, as described in Gupta 2018]** — [APSIPA 2018](https://smcnus.comp.nus.edu.sg/archive/pdf/2017-2018/2018_APSIPA2018_automatic-evaluation-singing.pdf)
- The same inventors hold a US patent covering pitch-histogram sharpness for singing quality. **[SEARCH]** — [US11972774B2](https://patents.google.com/patent/US11972774)
- BERT-APC estimates each note's stable pitch, then infers the intended note from musical context, without a reference. It assumes the input is singing. **[ABSTRACT]** — [arXiv 2511.20006](https://arxiv.org/pdf/2511.20006)
- Kumar et al. 2026 locate singing mistakes in time, but compare against a teacher's recording. **[ABSTRACT plus parts]** — [arXiv 2602.06917](https://arxiv.org/pdf/2602.06917)

### Inferences
- Histogram sharpness is unstable in 1-2 s, which may hold only one to four notes. Use it over a phrase or whole take as slow context, not as the local score.
- Any score must handle a monotone voice: flat pitch gives a high "note" share but little tune. Add a movement term, such as the number of distinct note levels over the last 3-4 s, and report "one steady note" as its own case. A real melody can also repeat one note, so do not call it an error.
- Off-key and tuneless are different. Semitone-grid fit measures the first. Note stability measures the second. Keep them apart.

### Gaps
- No local "singability" or "melodicness" model for audio was found in the searches made.

## Q5. Aligning a second take (hum) to a first take (words), and splicing

### Takeaway
Energy-pattern alignment is what commercial tools use and it needs no words, so it is the natural first choice for a hum. The safer design is to take only the *pitch* from the hum and keep the voice from the first take. No source found tests hum-to-words alignment.

### Cited Findings
- VocAlign analyses both signals with the same spectrum analyser to make time-varying energy patterns, finds the best warping path by pattern matching, then time-stretches the second signal. **[OPENED]** — [VocAlign manual](https://www.synchroarts.com/manuals/legacy/VocALignProject3.3/Standalone/Manual/A_What_is_Vocalign.htm)
- VocAlign 6 can match pitch as well as timing. **[OPENED]** — [VocAlign 6 guide](https://www.synchroarts.com/manuals/VocAlign6Standard/Manual/HTML/what-is-vocalign-6-standard.html)
- NHSS (speech against singing of the *same words*): median word-boundary error was 0.181 s with MFCC and DTW, 0.165 s with tandem features, and 0.072 s when speech-recognition alignment came first. 7 h, 10 singers; offered for research purposes. **[OPENED]** — [NHSS](https://arxiv.org/pdf/2012.00337)
- Yong and Nam 2018: DTW on spectrograms failed near vibrato and pitch bends, and the detours caused audible artefacts. They used melodic plus phoneme features and smoothed the path before time-stretching. **[OPENED]** — [ICASSP 2018](https://mac.kaist.ac.kr/pubs/YongNam-icassp2018.pdf)
- Canonical time warping (CCA with DTW) was more robust than DTW to pitch shift and time stretch, for singing against singing. **[OPENED in part]** — [arXiv 1711.08600](https://arxiv.org/pdf/1711.08600)
- GAME's `align` command accepts known word boundaries and estimates notes inside them. **[OPENED]** — [GAME](https://github.com/openvpi/GAME)
- Logic Pro Quick Swipe Comping merges the best parts of takes and adds crossfades; a tutorial gives 10 ms as the default. **[SEARCH; the Apple page text did not load]** — [Apple guide](https://support.apple.com/guide/logicpro-ipad/lpipf8218b82/ipados), [MusicTech tutorial](https://www.musictech.net/tutorials/logic-pu-2/)
- Tapping: speech-tapping studies report that taps land near vowel onsets. **[SEARCH, one search]** — [Konstanz repository](https://kops.uni-konstanz.de/server/api/core/bitstreams/783996b2-6c04-4316-8b36-5bc2f13d64b3/content)
- Syllable nuclei: a Praat script by de Jong and Wempe (2009) detects them and measures speech rate. **[Seen only as reference 59 in Ozaki et al.]** — [Science Advances](https://research.gold.ac.uk/36542/1/Ozaki_2024.pdf)
- Tools: librosa (includes DTW) ISC; Parselmouth GPL-3.0; mir_eval MIT. **[OPENED: licences only]** — [librosa](https://github.com/librosa/librosa), [Parselmouth](https://github.com/YannickJadoul/Parselmouth), [mir_eval](https://github.com/mir-evaluation/mir_eval)

### Inferences
- MFCC and phoneme features should not be used between hum and words: the hum has no vowels or consonants to match.
- Suggested order for a short patch (untested):
  1. Limit the search to the weak region plus a margin on each side.
  2. In the words, find syllable centres (energy peaks in voiced frames). In the hum, find note starts (energy dips and pitch jumps).
  3. If the counts match, pair them one to one and warp linearly between pairs.
  4. If not, use DTW on normalised log-energy, its rise, and the voiced flag, with a slope limit. Allow one syllable over several notes and several syllables on one note.
  5. If path cost is high, ask again instead of guessing.
- Playing the first take quietly while the user hums, or having them tap syllables, would remove most of the alignment problem. This is a design suggestion without a source.
- Splice the *pitch curve*, not two different voices: put the hum's notes under the original words with a vocoder. Start and end the patch at breaths, silences or unvoiced consonants. If audio must be joined, use a short crossfade at a low-energy point after matching loudness.
- Register check: a hum may be an octave away or in another key. Compare the hum with clear notes on both sides of the gap. An octave shift is safe to fix automatically; another key shift is a guess and should be played back to the user.
- Humming one or two seconds *before and after* the gap gives overlap for both timing and key.

### Gaps
- No open benchmark of paired hum and words was found, and no accuracy for this case. One search for a system combining recorded words with a hummed melody found none; that does not show it is new.
- Rhythm transfer and tap-to-rhythm got only one search, which found no ready tool that maps taps onto sung syllables. Treat this as not properly covered.
- Melodyne comping was not verified. No measured study of audible splice artefacts was found.

## Q6. Evaluation metrics for localisation

### Takeaway
Report window-level AUROC and F1, plus event-level F1 with a stated time tolerance. Split by singer, and compare with simple baselines and human agreement.

### Cited Findings
- Sound event detection uses segment-based scores (fixed grid, for example 1 s) and event-based scores (matched events with a time collar). **[SEARCH]** — [Mesaros et al. 2016](https://www.mdpi.com/2076-3417/6/6/162), [DCASE metrics](https://dcase.community/challenge2017/metrics)
- `sed_eval` implements both. MIT. **[OPENED: licence only]** — [sed_eval](https://github.com/TUT-ARG/sed_eval)
- PSDS was proposed to reduce dependence on collars and one threshold. **[SEARCH]** — [arXiv 1910.08440](https://arxiv.org/pdf/1910.08440)
- Kumar et al. report frame scores with and without a collar *and* event scores for singing mistakes. Event scores were far lower for the same systems in the tables I saw. **[OPENED in part]** — [arXiv 2602.06917](https://arxiv.org/pdf/2602.06917)
- Sarasola used macro-averaged F-score because classes were unbalanced, and kept speakers separate between training and test. **[OPENED]** — [Applied Sciences](https://www.mdpi.com/2076-3417/9/15/3140/pdf)

### Inferences
- Suggested set: AUROC and average precision per window; macro F1 on a 0.5 s grid; event F1 with a 0.5 s collar, also at 0.25 s and 1 s; calibration error; agreement between raters. Confidence intervals by resampling singers, not windows.
- For the product, the most useful number is "share of requests to hum that were needed", since a false alarm annoys the user.
- Baselines to beat: always "tune", voiced probability only, F0 slope only, PV + PN.

### Gaps
- No standard metric or public test set for local tune presence was found.

## Technical shortlist for a laptop CPU

### Takeaway
Start with an explainable score from pitch stability per syllable, plus agreement with the note finder. Train a small model only if labelled takes from untrained singers become available.

### Cited Findings
| Rank | Option | Evidence | Needs training? | Licence |
|---|---|---|---|---|
| 1 | Note share + voiced share, 100 cents / 150 ms ([Sarasola](https://www.mdpi.com/2076-3417/9/15/3140/pdf)) | F 0.91-0.92 on second dataset, whole segments | Small SVM or thresholds | Re-implement; no code seen |
| 2 | Absolute within-syllable pitch slope in semitones/s, as a continuous value ([Tierney](https://eprints.bbk.ac.uk/id/eprint/22104/3/22104.pdf)) | r = -0.40 with listener ratings (48 phrases). The 0.32 threshold version was not tested against ratings | No | Re-implement |
| 3 | Agreement between two trackers ([Rosenzweig](https://www.uni-potsdam.de/fileadmin/projects/soundscapelab/PapersMusic/2021/2021_RosenzweigSM_GVM_ICASSP.pdf)) | Idea tested for F0 only | No | Depends on trackers |
| 4 | STM + SVM ([Albouy](https://www.nature.com/articles/s41467-024-49040-3)) | 84.5% on unseen societies | Yes | Open data and MATLAB code; terms not checked |
| 5 | Small GRU on log-mel ([SR-SAD-LC](https://arxiv.org/pdf/2512.09713)) | Good at 2 s, weak on rap | Yes | No code found in the paper text read |

### Inferences
- Proposed first version (a design, not a published or tested method). F0 at 10 ms; median filter; remove vibrato; split into syllable-like units at energy dips. For each unit, take the absolute slope in semitones/s as a continuous feature. Do not use the glissando threshold as the rule. If it means 0.32/T squared semitones/s (convention not checked in Mertens), a 0.15 s syllable could move at about 14 semitones/s, roughly 2 semitones in total, and still count as level. Short speech syllables would then pass. Plot it only as a reference line.
- Then, every 0.5 s over a 2 s window: tune score = logistic combination of (a) share of voiced time in 100-cent / 150 ms notes, (b) duration-weighted mean absolute slope of the units, (c) note agreement between two trackers. Track the number of distinct note levels over 3-4 s separately for the monotone case.
- Smooth with a two-state model or hysteresis with a minimum region of about 1 s, so the app marks a few clear places, not flickering dots. Use a third state, "not sure".
- Quiet or noisy audio also breaks pitch tracking. Check level and noise first, so a poor recording is not reported as "no tune".
- Each ingredient is published by others. Do not claim any of them, or simply joining them, as new. I did not find these tested in the searches made, which is not proof that nobody has: local labels from listeners on untrained singers; and whether asking for a hum only in weak places gives a better tune than redoing the take.
- First test needing no new recordings: join spoken and sung versions of the same lyrics from a paired set such as NHSS at known times, and check localisation. This is only a sanity check: joins are artificial, and singers are professionals. It cannot support a claim about real users.

### Gaps
- Speed of any option on our laptop was not measured.
- Real untrained speech-like singing with local listener labels is the main missing data.
