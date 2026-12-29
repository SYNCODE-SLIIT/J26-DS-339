# Repairing technically bad voice recordings for a fixed pYIN note reader

Checked 28 December 2026. "Read" = the paper text, licence file or source code was opened. "Search only" = seen in a search summary, not opened. "Unverified" = no reliable source found. Nothing here was run on our recordings or timed on our laptop.

Licence rule used below: a repository licence is not proof of a weights licence. Where the authors do not state one for the weights, this says so.

## 1. Which denoisers work on singing or humming, and which remove it?

### Takeaway
Speech-trained enhancers do worse on singing than on speech, and models retrained on singing or music do clearly better. Speech denoisers and default spectral gating also change an already fairly clean waveform a lot. No source tested humming, and none measured notes read after denoising, so every candidate needs our own test, starting with "do clean hums survive?".

### Cited Findings

**The best direct numbers on sung voice (AES 2023; mostly stationary noise, input already about 27 dB SI-SDR)**

| Method | SI-SDR on VocalSet (higher is better) | CPU speed (times real time) |
|---|---|---|
| Untouched noisy input | 27.4 | - |
| noisereduce (spectral gating) | 8.09 | 25.2 |
| RNNoise | 6.58 | 39.9 |
| DCUNet trained on speech, vocals, guitar and music | 28.9 | 2.14 |
| Tape It (network steering a spectral gate) | 30.0 | 26.8 |
| HDemucs retrained on the same mixed sources, stationary noise | 34.5 | 1.80 |
| HDemucs retrained the same way, but with DNS noise | 32.6 | not listed |

- All rows are from [High-Fidelity Noise Reduction with Differentiable Signal Processing](https://arxiv.org/pdf/2310.11364) (read, Tables 1 and 3). CPU was a 2.5 GHz Xeon, 12 s stereo at 44.1 kHz.
- Read this table with care. It shows a large waveform change on input that was already good, not proof of lost notes. noisereduce is just as harsh on speech (27.9 to 5.73 on VCTK), so its damage is not special to singing. On the perceptual distance FAD (lower is better) for VocalSet, noisereduce improved the input (0.148 to 0.117) while RNNoise made it worse (0.148 to 0.181) — [same paper](https://arxiv.org/pdf/2310.11364).
- The same paper says training to remove only stationary noise is critical when extending speech models to music, because broader training gave more artifacts — [same paper](https://arxiv.org/pdf/2310.11364).
- Its HDemucs is a retrained denoiser, not the public music separation checkpoint. I found no released weights or code for it or for Tape It (searched only lightly).

**Speech enhancers lose more on singing than on speech**
- SingVERSE applied the same damage to 255 speech and 255 singing clips. Word error rate, speech then singing: FRCRN 0.167 / 0.336; NSNet2 0.188 / 0.486; Demucs (speech denoiser) 0.216 / 0.498; TF-GridNet 0.159 / 0.463; SGMSE+ 0.249 / 0.430; VoiceFixer 0.261 / 0.457; AnyEnhance 0.142 / 0.300 — [SingVERSE](https://arxiv.org/html/2509.20969v1) (read through a page summary). Sung words may be harder to recognise anyway, so the similarity scores matter too: TF-GridNet speaker similarity 0.934 / 0.860, NSNet2 0.934 / 0.886.
- Adding singing to the training data improved results on real singing without hurting speech — [SingVERSE](https://arxiv.org/html/2509.20969v1).
- SingVERSE has 3,971 real noisy/clean singing pairs (about 18.4 h, 19 places, phones and professional microphones). It reports no pitch or note metric. The dataset licence is not stated in the paper — [SingVERSE](https://arxiv.org/html/2509.20969v1).
- A user of Resemble Enhance reported that a clean studio singing recording was "partially eliminated" — [issue 34](https://github.com/resemble-ai/resemble-enhance/issues/34) (one user report).
- A user of DeepFilterNet working on singing said it often works but "some parts are very bad", and asked for a strength control — [issue 659](https://github.com/Rikorose/DeepFilterNet/issues/659) (one user report).
- The DNS Challenge 2021 clean speech set had 8.80 h of singing (from VocalSet) against 562.72 h of read speech — [DNS Challenge](https://arxiv.org/pdf/2009.06122) (search only). Humming is not listed as a category.

**Singing-aware options**
- MBTFNet is built for singing voice enhancement and reports beating speech enhancement and separation models — [MBTFNet](https://arxiv.org/html/2310.04369v1) (search only). No released weights found.
- A small (about 450,000 parameter) 16 kHz vocal denoiser trained on VocalSet, GTSinger, Saraga, CommonVoice and others gains only 0.21 PESQ on stationary and 0.12 on non-stationary noise, with 6.2 ms latency — [Band-Grouped Vocal Denoising](https://arxiv.org/pdf/2603.29326) (read). No code found.
- AnyEnhance handles noise, echo, clipping and lost bandwidth for speech and singing. The full model has 363.6 M parameters and takes 0.254 of real time on a GPU — [AnyEnhance](https://arxiv.org/pdf/2501.15417v3) (read). No CPU time given.
- The public checkpoint is a different, smaller 45.68 M parameter challenge baseline — [AnyEnhance-v1](https://github.com/viewfinder-annn/AnyEnhance-v1). Repository MIT; no separate weights licence seen. It also needs a DAC codec and w2v-BERT 2.0 download.

**Vocal separation models used as denoisers**
- Vocal enhancement before pitch tracking has helped singing: harmonic/percussive separation (HPSS) first "significantly" improved the tandem pitch algorithm on MIR-1K mixes at -5 to 5 dB — [Hsu et al. 2012](https://pnlwang.github.io/papers/HWJH.taslp12.pdf) (read). The interference was music, and the tracker was not pYIN.
- Demucs says CPU processing takes about 1.5 times the track length — [Demucs README](https://github.com/facebookresearch/demucs). For 10 s that is about 15 s, the whole budget, on unknown hardware.

**Licences and practical status**

| Tool | Code | Weights | Tested on singing? |
|---|---|---|---|
| [noisereduce](https://github.com/timsainb/noisereduce) | MIT | none needed | Yes, poor by default (above) |
| [RNNoise](https://github.com/xiph/rnnoise) | BSD-3 | not separately checked | Yes, poor (above) |
| [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) | MIT or Apache-2.0 | same, stated by authors | User report only |
| [GTCRN](https://github.com/Xiaobin-Rong/gtcrn) | MIT | not separately checked | No evidence found |
| [ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio) | Apache-2.0 | not separately checked | FRCRN, yes, weaker than on speech |
| [Facebook denoiser](https://github.com/facebookresearch/denoiser) | CC BY-NC 4.0 | same repository | "Demucs" row above appears to be this family (unverified) |
| [Demucs](https://github.com/facebookresearch/demucs) (music separation) | MIT | not separately checked | Trained on songs, not on noisy solo voice |
| [Resemble Enhance](https://github.com/resemble-ai/resemble-enhance) | MIT | not separately checked | User report of damage |
| [VoiceFixer](https://github.com/haoheliu/voicefixer) | MIT | not separately checked | Yes, weaker than on speech |
| [SGMSE](https://github.com/sp-uhh/sgmse) | MIT | not separately checked | Yes, weaker than on speech |
| [Mel-Band RoFormer vocals](https://huggingface.co/KimberleyJSN/melbandroformer) | MIT ([code](https://github.com/lucidrains/BS-RoFormer)) | MIT on model card | Vocal separation; not tested as a hum denoiser |
| [aufr33 RoFormer denoise](https://huggingface.co/poiqazwsx/melband-roformer-denoise) | MIT ([runner](https://github.com/ZFTurbo/Music-Source-Separation-Training)) | none stated on the mirror opened | Made for vocals; only self-reported scores |

### Inferences
- DPDFNet removing hums is not a surprise: it is a [boosted DeepFilterNet2](https://arxiv.org/html/2512.16420v2), a speech model, and a held hum has no consonants and a steady spectrum, which looks like background.
- Default noisereduce may still be usable gently. When no noise clip is given it treats the whole signal as the noise sample ([README](https://github.com/timsainb/noisereduce)), so a long held note can raise its own threshold. Giving it only the pauses as the noise clip should be safer. Untested.
- Generative repair (AnyEnhance, VoiceFixer, Resemble Enhance, SGMSE) can invent plausible sound. For us that means possibly wrong notes that sound clean, so these are poor first choices.

### Gaps
- No source tests any denoiser on humming.
- No CPU timing found for Mel-Band RoFormer; one page only says CPU is much slower. Must be timed here.
- The table covers high input quality only, not very noisy recordings.
- No tool's delay or output length was checked. Before scoring notes, compare each output with its input for equal length and use cross-correlation to find any shift.

## 2. Declipping, echo removal, level repair and mains hum

### Takeaway
Level needs only a gain change. Classic declipping is well studied but its published MATLAB timings are too slow for us; one sung-voice study shows echo hurts plain YIN badly and echo removal gives a real but partial gain. For pYIN itself, echo looks much less harmful than background sound (section 3).

### Cited Findings

**Declipping**
- The standard survey compared many methods on 7 s music excerpts. It prefers social sparsity, NMF, weighted l1 and SPADE, and calls SPADE variants attractive when time matters — [declipping survey](https://arxiv.org/pdf/2007.07663) (read).
- MATLAB time for one second of 44.1 kHz audio: A-SPADE 22 to 64 s, S-SPADE 14 to 52 s, plain l1 about 20 s, social sparsity about 2 min, NMF about 30 min, Janssen 5 to 15 s for light clipping but about 16 min for severe clipping — [same survey](https://arxiv.org/pdf/2007.07663).
- A later page says social sparsity with crossfading matches the top consistent methods at about one tenth of the cost — [survey web page](https://rajmic.github.io/declipping2020/) (read through a page summary).
- Code: [declipping2020_codes](https://github.com/rajmic/declipping2020_codes), GPL-3.0, MATLAB plus LTFAT. Also [spade-declipping](https://github.com/andryr/spade-declipping), MIT, small and not checked for quality.
- The survey covers clipping in the digital domain only. Clipping in the microphone's analogue stage is different and needs other methods — [survey](https://arxiv.org/pdf/2007.07663).
- Tested on singing: VRDMG (diffusion) raised dry vocals from 6.42 (clipped) to as much as 11.83 SI-SDR at the harsher setting. It needs about 3 minutes (1D model) or 45 minutes (CQT model) on an RTX 3090 — [VRDMG](https://arxiv.org/pdf/2309.06934) (read; the paper does not make clear whether that time is per clip or per batch). Not usable here either way.
- [CQTdiff](https://github.com/eloimoliner/CQTdiff) is MIT code. It is the method VRDMG builds on, tested on piano — [VRDMG](https://arxiv.org/pdf/2309.06934).

**Echo (reverberation)**
- A 2013 thesis tested sung voice in real rooms, then removed echo before the same unchanged pitch trackers. Overall accuracy for YIN:

| Echo time (RT60) | YIN alone | YIN after NML echo removal |
|---|---|---|
| dry | 91.1% | 90.7% |
| 250 ms | 78.2% | 80.9% |
| 370 ms | 73.2% | 77.2% |
| 480 ms | 65.6% | 67.0% |
| 700 ms | 72.9% | 79.3% |
| 830 ms | 62.8% | 66.0% |

  Source: [UPF thesis](https://zenodo.org/records/1181812/files/Hector-Parra-Master-Thesis-2013.pdf) (read, appendix). YIN was best when dry and fell the most with echo.
- In the same thesis two of three echo removers (NMF and ITD) did not help, and below about 100 to 200 ms echo removal could make things worse — [same thesis](https://zenodo.org/records/1181812/files/Hector-Parra-Master-Thesis-2013.pdf).
- [nara_wpe](https://github.com/fgnt/nara_wpe) (MIT) is classic weighted prediction error echo removal, with no trained weights. It is made for speech; no singing test found.
- Vocal echo removers: [anvuew Mel-Band RoFormer](https://huggingface.co/anvuew/dereverb_mel_band_roformer), weights GPL-3.0, trained on dry mono solo singing and speech, self-reported SDR 19.17 and 20.40 (mono version). [Sucial de-reverb/echo](https://huggingface.co/Sucial/Dereverb-Echo_Mel_Band_Roformer), weights CC BY-NC-SA 4.0. No independent test found for either.

**Level**
- librosa's pYIN divides the difference function by its own running mean — [librosa source](https://github.com/librosa/librosa/blob/main/librosa/core/pitch.py) (read; library licence ISC).
- Neural trackers can be level-sensitive: SwiftF0 does not normalise, and its authors say to scale recordings whose peak is below about -35 dBFS — [SwiftF0 README](https://github.com/lars76/swift-f0).

**Mains hum**
- Audacity advises a notch at 50 or 60 Hz, then further notches at the harmonics seen in the spectrum — [Audacity manual](https://manual.audacityteam.org/man/notch_filter.html) (search only).
- A narrow fixed notch can miss drifting hum, and a wide one removes wanted signal. An adaptive method estimates the hum frequency first and then removes its harmonics; open MATLAB code, tested on neural signals and not audio — [arXiv 1402.6862](https://arxiv.org/pdf/1402.6862) (search only).

### Inferences
- A very quiet file changes nothing for pYIN by itself, because the running-mean division cancels gain. What hurts is the noise that is close to the voice, or low bit depth. So boosting alone will help listeners and any later stage with a fixed level threshold, but not pYIN's pitch.
- Clipping flattens peaks but keeps the period, so pYIN should tolerate it better than noise or echo. Declipping may matter mostly for the listener. This is reasoning, not a sourced result; check it before spending effort on declipping.
- The survey times are for 44.1 kHz MATLAB. A light 22 kHz version could be faster, but fitting 10 s into the budget is unproven.
- The "hum removal" trap: harmonics of 50 Hz (100, 150, 200 Hz) are inside the range of low male humming. Only notch lines that stay equally strong during pauses.

### Gaps
- The thesis used YIN, not pYIN, and NML's code or licence was not identified.
- No study found of clipping or mains hum against pYIN on singing.

## 3. How robust are pYIN and other trackers, and can a robust pitch line rebuild the voice?

### Takeaway
For pYIN, realistic background sound is the main damage; echo costs much less, and steady hiss barely changes its pitch. SwiftF0 and RMVPE are far more robust and fast on CPU, so using one to guide a filter or resynthesis is well founded, but I found no published test of that with pYIN as the reader.

### Cited Findings

**Largest common test: 19 trackers, 10 datasets, pitch F1 within 50 cents** — [Pitch Detection Benchmark v2.1](https://github.com/lars76/pitch-benchmark/blob/main/BENCHMARK.md) (read; code MIT, data CC BY-NC-SA 4.0)

| Tracker | Clean | Background sound | Echo | Both | CPU speed, one core (times real time) |
|---|---|---|---|---|---|
| SwiftF0 | 0.949 | 0.754 | 0.784 | 0.636 | 179.6 |
| RMVPE | 0.943 | 0.749 | 0.786 | 0.604 | 13.6 |
| FCPE | 0.935 | 0.716 | 0.744 | 0.566 | 27.8 |
| PESTO | 0.868 | 0.663 | 0.674 | 0.496 | 20.0 |
| Praat | 0.925 | 0.557 | 0.706 | 0.433 | 525.3 |
| pYIN | 0.678 | 0.407 | 0.605 | 0.347 | 9.6 |

- Average cost of each factor for pYIN: background sound -0.270, echo -0.066, microphone filtering -0.006. Its echo loss is the smallest of all ranked trackers (SwiftF0 -0.147, RMVPE -0.153), though pYIN starts from a low clean score, which may hide part of the loss — [same benchmark](https://github.com/lars76/pitch-benchmark/blob/main/BENCHMARK.md).
- Overall CREPE scores 0.689 at only 0.4 times real time; pYIN scores 0.506 and is last of the 18 ranked trackers. On Vocadito (solo singing) alone: RMVPE 0.862, SwiftF0 0.847, pYIN 0.653 — [same benchmark](https://github.com/lars76/pitch-benchmark/blob/main/BENCHMARK.md).
- pYIN's voicing F1 is 0.656, against 0.844 for SwiftF0. In the report's separate pitch accuracy table, 82.4% of pYIN's pitches are within 50 cents, against 91.4% for SwiftF0 — [same benchmark](https://github.com/lars76/pitch-benchmark/blob/main/BENCHMARK.md).
- Cautions: the benchmark author also wrote SwiftF0. The [wrapper](https://github.com/lars76/pitch-benchmark/blob/main/algorithms/pyin.py) uses librosa's default window, not our 4096 at 22050 Hz. It also ignores librosa's own voiced/unvoiced decision and applies one threshold to the probabilities instead, so pYIN's poor voicing score may partly come from the wrapper.

**White noise only (MIR-1K singing, pitch accuracy on voiced frames)** — [SWIPE kernels paper](https://arxiv.org/pdf/2507.11233) (read, Table 5)

| Tracker | Clean | 5 dB | 0 dB | -5 dB | -10 dB |
|---|---|---|---|---|---|
| pYIN (no path smoothing) | 95.4 | 95.3 | 95.1 | 93.7 | 85.8 |
| SWIPE | 96.2 | 93.9 | 91.2 | 85.6 | 75.2 |
| PESTO | 94.6 | 93.3 | 92.9 | 90.1 | 81.7 |

**Humming and singing with pub noise and phone distortion** — [Molina et al., ISMIR 2014](https://archives.ismir.net/ismir2014/paper/000147.pdf) (read, Table 1; 4,431 MIR-QBSH queries)

| Tracker, overall accuracy % | Clean | 15 dB | 15 dB + phone | 5 dB | 5 dB + phone |
|---|---|---|---|---|---|
| pYIN | 90 | 90 | 85 | 79 | 72 |
| YIN | 86 | 82 | 75 | 48 | 44 |

- The paper also says pYIN gave the best song retrieval on highly degraded signals. It used the original plug-in (512-sample blocks, 80-sample step), not librosa.
- The paper also shows two pitch lines with the same accuracy score can give very different retrieval, because wrong pitches in silent parts matter — [same paper](https://archives.ismir.net/ismir2014/paper/000147.pdf).

**Other noise results**
- From 10 dB to 0 dB in pub noise, CREPE loses 29.67% and RMVPE 10.07%; in white noise 3.96% and 1.08% — [RMVPE](https://arxiv.org/pdf/2306.15412) (read).
- At 0 dB white noise: FCPE 97.09, RMVPE 97.39, CREPE 94.07, PESTO 95.48 on MIR-1K; several were trained on that dataset — [FCPE](https://arxiv.org/html/2509.15140v1) (read through a page summary). No echo test.
- CREPE beats pYIN at every noise level in pub and white noise, but pYIN is better in brown (low-frequency) noise — [CREPE](https://arxiv.org/pdf/1802.06182) (read).

**Tracker licences (code):** [SwiftF0](https://github.com/lars76/swift-f0) MIT, model bundled in the package; [RMVPE](https://github.com/Dream-High/RMVPE) Apache-2.0; [FCPE](https://github.com/CNChTu/FCPE) MIT; [PESTO](https://github.com/SonyCSLParis/pesto) LGPL-3.0; [CREPE](https://github.com/marl/crepe) MIT; [torchcrepe](https://github.com/maxrmorrison/torchcrepe) MIT. No separate weights licence was looked for except where stated.

**Using a pitch line to clean the voice**
- PercepNet uses a comb filter at the pitch period to remove noise between harmonics, with a separate strength per band — [PercepNet](https://arxiv.org/pdf/2008.04259) (search only). Speech.
- A learnable comb filter paper reports beating PercepNet and DeepFilterNet, and warns that fixed comb filters damage speech when the pitch estimate is wrong — [learnable comb filter](https://arxiv.org/pdf/2306.00812) (read, first page). Speech.
- The tandem algorithm alternates pitch estimation and pitch-based masking, and was adapted to singing with music — [Hsu et al. 2012](https://pnlwang.github.io/papers/HWJH.taslp12.pdf) (read in part).
- Parametric resynthesis predicts clean WORLD parameters (including pitch) from noisy speech and rebuilds the voice — [Speech Denoising by Parametric Resynthesis](https://arxiv.org/pdf/1904.01537) (search only). Speech.
- The [WORLD vocoder](https://github.com/mmorise/World) has a BSD-style licence (licence file read).

### Inferences
- The sources partly disagree. The benchmark puts pYIN last, with weak voicing. The older humming test shows pYIN holding at 90% down to 15 dB pub noise and falling only at 5 dB (79%). Settings differ, so neither predicts our reader.
- Consequence: at moderate noise there may be little to gain and something to lose, so repair should act only when the recording is clearly bad, and the original must stay available. Score pitch and voicing separately on our own data to see which one fails.
- Cheapest promising design: SwiftF0 pitch line and confidence, then (a) turn down pauses, (b) keep energy near the harmonics, (c) mix with the original. By the benchmark speed, 10 s of SwiftF0 is about 0.06 s of CPU; RMVPE about 0.7 s.
- For a badly damaged file, a simple harmonic tone rebuilt from the robust pitch line would be easy for pYIN to read and keeps timing exactly. But the reader would then only repeat SwiftF0's opinion, including its mistakes. Report it as "reading by SwiftF0, delivered as audio", not as audio repair.
- SwiftF0 reports any pitched sound, including background music in pauses ([README](https://github.com/lars76/swift-f0)), so this approach fails with a radio or a second voice.

### Gaps
- No numbers found for pYIN with a 4096 window at 22050 Hz under noise or echo.
- No published test of comb filter, harmonic mask or vocoder resynthesis scored by pYIN notes.

## 4. What do browser settings do to humming and singing?

### Takeaway
Ask for raw audio (all three settings off) and check what was actually applied. There are credible field reports of held sung notes fading, but no controlled study, and one person who turned off noise suppression and gain control saw no improvement. That report does not say echo cancellation was also turned off, so "all three off" was not shown to fail.

### Cited Findings
- The W3C text says noise suppression and automatic gain are sometimes better off "so that the audio is not altered" — [W3C Media Capture](https://www.w3.org/TR/mediacapture-streams/) (read).
- A plain `false` is only a request: the browser tries, and does not fail if it cannot. `{exact: false}` makes it fail instead — [MDN noiseSuppression](https://developer.mozilla.org/en-US/docs/Web/API/MediaTrackConstraints/noiseSuppression) and [MDN autoGainControl](https://developer.mozilla.org/en-US/docs/Web/API/MediaTrackConstraints/autoGainControl) (read).
- A device may report that a feature cannot be turned off — [W3C](https://www.w3.org/TR/mediacapture-streams/) (read).
- Field report, 2020: a note sung for about 7 seconds in Chrome gets steadily quieter for the other caller. A 2023 report says it becomes too quiet after about 3 seconds of a held vowel, on Chrome, Firefox and Safari, worst on one Samsung tablet. That person set noiseSuppression and autoGainControl to false with no clear change. Replies blame noise suppression, gain control or echo cancellation; none was confirmed — [discuss-webrtc thread](https://groups.google.com/g/discuss-webrtc/c/PDZYMzAI-_Y) (read through a page summary). These were live calls, not local recordings.
- WebRTC's own noise suppressor estimates noise per frequency as a slow low quantile, moving up by 0.25 and down by 0.75 of a step — [quantile_noise_estimator.cc](https://webrtc.googlesource.com/src/+/refs/heads/main/modules/audio_processing/ns/quantile_noise_estimator.cc). Its long block is 200 frames of 160 samples — [ns_common.h](https://webrtc.googlesource.com/src/+/refs/heads/main/modules/audio_processing/ns/ns_common.h). Strongest attenuation is about 21 dB — [suppression_params.cc](https://webrtc.googlesource.com/src/+/refs/heads/main/modules/audio_processing/ns/suppression_params.cc) (all read).
- Mozilla's WebRTC blog says default audio is tuned for talking, not music — [Mozilla](https://blog.mozilla.org/webrtc/fiddle-of-the-week-audio-constraints/) (search only, old).
- In 2017 tests (Chrome 62, Firefox 56, Safari 11) echo cancellation was on by default in all three — [addpipe](https://blog.addpipe.com/getusermedia-audio-constraints.md) (read through a page summary; outdated, current defaults not verified).
- A `voiceIsolation` setting appears in the draft extensions — [W3C mediacapture-extensions](https://w3c.github.io/mediacapture-extensions/) (read in part).
- Zoom users report notes cut out by noise suppression, and some fixed it only by turning off Windows "Audio Enhancements" — [Zoom community](https://community.zoom.com/t5/Zoom-Meetings/Audio-cutting-out-for-musical-instruments/m-p/102621) (search only, anecdotes).

### Inferences
- The code gives a plausible cause: a note held longer than about 2 seconds (200 blocks at 16 kHz) can enter the noise estimate and be turned down. This is my reading of the code, not a measurement.
- Automatic gain also raises noise in pauses and flattens loudness, which hurts any loudness-based note splitting. pYIN's pitch itself is not sensitive to gain (section 2).
- Practical steps: request all three off; read `track.getSettings()` and save it with each recording; set `voiceIsolation: false` where supported; tell users that phone or Windows effects can still act. Prevention here is safer than repair, since audio already removed cannot be recovered.

### Gaps
- No controlled measurement of these settings on humming, singing or note reading. A short test (same hum, settings on and off, two browsers and one phone) would fill this.

## 5. Has anyone repaired audio so that a fixed note reader reads it better?

### Takeaway
I found no paper that repairs a solo sung or hummed recording and scores it by a fixed, unchanged note transcriber. The parts exist separately: echo removal before fixed pitch trackers on singing (2013), and enhancement for a black-box speech recogniser (2021 on). This was a limited search, so say "we found none", not "none exists".

### Cited Findings
- **Closest on singing:** Hector Parra Rodriguez, "Study of reverberation robust pitch estimators for the singing voice", master's thesis, Universitat Pompeu Fabra, 2013 — [thesis](https://zenodo.org/records/1181812/files/Hector-Parra-Master-Thesis-2013.pdf). It used three echo removers as preprocessors for unchanged YIN, TWM, SAC and MELODIA on singing. It scores the pitch line, not notes; covers echo only; and the repair was not tuned for the tracker.
- **Closest on "fixed black-box reader":** Sawata, Kashiwagi and Takahashi, "Improving Character Error Rate Is Not Equal to Having Clean Speech: Speech Enhancement for ASR Systems with Black-box Acoustic Models", ICASSP 2022 — [arXiv 2110.05968](https://arxiv.org/abs/2110.05968) (abstract read). They train speech enhancement for a black-box recogniser, alternating with a network that imitates its error rate. The current abstract reports 8.8% relative improvement in character error rate; a search summary of an earlier version gave 7.3%. Speech, not notes.
- **Closest on "change the audio, keep the music transcriber":** Andrew McLeod, "No Data Required: Zero-Shot Domain Adaptation for Automatic Music Transcription" (TAPS; ICASSP per search result, year not confirmed) — [paper](https://apmcleod.github.io/pdf/icassp-taps.pdf) (first page read). It treats a piano transcriber as a black box, transcribes pitch-shifted copies and combines the answers where the model is unsure, tested on other piano recordings, guitar and choir. It does not repair audio.
- **Closest on joint pitch and enhancement:** Zhang, Wang and Wang, "Densely-connected Convolutional Recurrent Network for Fundamental Frequency Estimation in Noisy Speech" — [Interspeech 2022](https://pnlwang.github.io/papers/ZWW.interspeech22.pdf) (read in part). A clean-trained pitch model works well on enhanced speech, but enhancement distortion limits it; training both together helps further. Speech, and the pitch model is not fixed.
- **The opposite approach:** ROSVOT retrains the transcriber with noise. Its results show how much noise costs older note readers: TONY, which is built on pYIN, falls from 43.9 to 28.4 (onset, pitch and offset F1) with 6 to 20 dB noise, while ROSVOT goes from 77.4 to 77.0 — [ROSVOT](https://arxiv.org/pdf/2405.09940) (read, Table 1). Code [MIT](https://github.com/RickyL-2000/ROSVOT). That TONY uses pYIN is background knowledge, not checked here.
- **A useful safety step:** mixing some original back into the enhanced signal ("observation adding") provably improves the signal-to-artifact ratio, and artifacts are what hurt recognisers most — [Ochiai et al.](https://arxiv.org/pdf/2404.14860) (abstract read). A 2026 method sets the mix from the fixed recogniser's own output, with no training — [Li et al.](https://arxiv.org/pdf/2602.20967) (abstract and introduction read). Speech.

### Inferences
- A sensible first pipeline, using only sourced parts: (1) fix level; (2) notch mains lines only if they are present in pauses; (3) gentle denoise with the pauses as the noise sample; (4) SwiftF0-guided pause gating and harmonic mask; (5) mix with the original; (6) keep the original if the repair does not help.
- Step 6 needs a rule that works without the true notes, for example agreement between pYIN on the repaired file and SwiftF0 on the original. This agreement rule is my suggestion and is untested; it can also reward shared mistakes.
- Each step is existing work. A possible contribution is the measured question "which repairs make a fixed note reader read hums better, and when do they harm?", not the tools themselves.
- Minimum test set: clean hums (must not get worse), then the same hums with pub noise, room echo, low level plus noise, clipping and mains lines, scored as notes. Compare against no repair and against simply reading with SwiftF0.

### Gaps
- The search was not a full literature review; patents, theses and non-English work were not covered.
- TAPS and the black-box enhancement paper were not read in full; do so before citing them as closest work.
