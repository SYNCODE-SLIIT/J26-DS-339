# Open datasets for repairing bad recordings of humming and singing

Checked 28 December 2026. No dataset was downloaded; pages, API records, licence files and (where stated) only the file list inside the archive were read.

How to read the tables
- **Direct** = the file address answered today with no login. "File list read" = the names inside the archive were read, so the audio is really there.
- **Commercial / Share** = what the licence text allows. BY = give credit. SA = shared changed versions need the same licence. NC = no commercial use. ND = no changed versions. This is not legal advice.
- A licence covers the recording, not always the song. Modern songs inside a CC BY set can still have their own copyright.
- Sizes are download sizes.

## Which sung or hummed datasets have a known written or intended tune?

### Takeaway
Four sets not on our "already used" list fit best: the sung and whistled imitation study (CC0, 1,530 sung phrases, target notes in every file name), the Queen Mary solo singing set (CC BY 4.0, 39 mostly amateur singers, scores known), SingBAP (CC BY 4.0, 14 people, scale patterns known, three microphones at once) and the Microsoft intended-pitch set (22 people, MIDI targets, but no licence written). The two classic query-by-humming sets, MIR-QBSH and IOACAS, are also alive at a newer address and have MIDI targets, but no licence was found for them.

### Cited Findings

**A. Best new finds**

| Dataset | What it holds | Size of set | Download | Licence | Commercial / Share | Quality | Tune known? | Access |
|---|---|---|---|---|---|---|---|---|
| Data from "Poor neuro-motor tuning of the human larynx" ([Zenodo 5001716](https://zenodo.org/records/5001716), Dryad doi 10.5061/dryad.504t7) | People imitate short 5-note melodies by singing, and also by whistling | 34 people, 1,530 sung + 1,530 whistled WAV (file list read) | 3.27 GB in 4 parts (xaa, xab, xac, xad: join, then unzip) + Experiment.zip 0.18 GB | CC0 | Yes / Yes | Experiment recordings; microphone and room not verified | **Yes, exactly**: names such as `s01_trial10_E3_D3_C3sharp_A2_C3.wav` carry the five target notes | Direct |
| Media Content for "Analysis of Intonation Trajectories in Solo Singing" ([Figshare 1482221](https://figshare.com/articles/dataset/Media_Content_for_Analysis_of_Intonation_Trajectories_in_Solo_Singing_/1482221)) | Unaccompanied singing on "ta" of Edelweiss, Do-Re-Mi, My Favourite Things; each three times; only a starting note and clicks were given | 39 people, 117 recordings, 21,762 notes ([paper](https://archives.ismir.net/ismir2015/paper/000233.pdf)) | 0.29 GB, mostly MP3 | CC BY 4.0 in the [DOI record](https://api.datacite.org/dois/10.6084/m9.figshare.1482221); the Figshare API licence field is empty | Yes / Yes for the recordings; the three songs are separate works | Mostly amateur singers; MP3 | **Yes**, but the download has **no note labels or score**: only audio and plots. The scores must be typed in by hand unless the notes site returns | Audio direct. Hand-corrected notes are at [soundsoftware](https://code.soundsoftware.ac.uk/projects/dai2015analysis-resources), which did not answer today |
| SingBAP ([Zenodo 20744738](https://zenodo.org/records/20744738)) | Scale and arpeggio patterns, one glide; plus video and body signals | 14 people: 7 inexperienced, 5 intermediate, 2 professional | 9.1 GB (VOICE_DATA.zip; about 23.7 GB unpacked) | CC BY 4.0 ([LICENSE.md](https://zenodo.org/records/20744738/files/LICENSE.md?download=1)) | Yes / Yes | **Same take on iPhone 14 Pro, MacBook Air and a Behringer C-3 microphone**, in a studio | **Yes as patterns** (for example 1-3-5-3-1), from different start notes; start note per take not verified | Direct |
| User-Specific Learning for Recognizing a Singer's Intended Pitch ([Microsoft Research page](https://www.microsoft.com/en-us/research/?p=326648)) | People sing simple songs (Twinkle, Frere Jacques, Old MacDonald, Mary Had a Little Lamb, Jingle Bells and others) and scales with a drum beat, after hearing an example | 22 people x 22 tunes = 484 WAV, + MIDI (file list read; the page text says 21 tunes) | 0.58 GB: https://rockicon.net/pitchtracking/public_pitch_data.zip | **None written** on the page | Unclear: ask first | Lab recordings; device not verified | **Yes**, MIDI, time-aligned | Direct, but ask for terms |
| Jingju a Cappella Recordings Collection, JaCRC ([Zenodo 6536490](https://zenodo.org/records/6536490)) | Beijing opera, solo voice; includes 75 recordings of amateur "students" (children and adults) copying a "teacher" | 314 voice recordings + 76 fiddle tracks | 7.1 GB | CC BY 4.0 for the new recordings; the 53 taken from the Singing Voice Audio Dataset (source "SVAD") have other terms | Yes / Yes, after removing SVAD files | Solo voice; opera style, far from pop | **Teacher take** exists for the students; line positions in scores are given, but the [score set](https://zenodo.org/records/3233843) is restricted | Direct |

- The Queen Mary paper says "Most of the participants in this study were amateur singers without professional training" and that starting notes were given but no other accompaniment — [ISMIR 2015 paper](https://archives.ismir.net/ismir2015/paper/000233.pdf)
- In SingBAP the 7 inexperienced singers first sang with no teaching (`before_instruction`) and again after a short lesson; the trained singers also sang in a breathy voice — [METHODS.md](https://zenodo.org/records/20744738/files/METHODS.md?download=1)
- SingBAP has some missing files because of technical failures; the list is in data_contents.pdf — [METHODS.md](https://zenodo.org/records/20744738/files/METHODS.md?download=1)
- The Microsoft page says participants sang "along with a drum beat, time-sync’d to the original MIDI tracks" and that only people who agreed to public release are included — [Microsoft Research](https://www.microsoft.com/en-us/research/?p=326648)

**B. Humming and query-by-humming**

| Dataset | What it holds | Size of set | Download | Licence | Commercial / Share | Quality | Tune known? | Access |
|---|---|---|---|---|---|---|---|---|
| CHAD hummings ([Hugging Face](https://huggingface.co/datasets/amanteur/CHAD_hummings)) | Crowd-sourced hums of song parts | 5,314 hums, 693 parts, 311 songs; people not stated | 1.6 GB | CC BY-NC 4.0 | No / Yes, non-commercial | Crowd-sourced, so probably real devices (not stated) | Song part known; matched to original audio, **no written notes** | Direct, not gated |
| Lyra-QBH ([Tencent page](https://lyracobar.y.qq.com/hum_dataset_eng.html)) | Unaccompanied hums, 9 to 10 seconds, **recorded on users' own phones** | 1,005 recordings, 97 people, 100 songs | Not stated | CC BY-NC 4.0 | No, ask the company / Yes, non-commercial | 8 kHz, 16-bit, phones | **Yes, 100 MIDI files** | Form; link by email within 3 days |
| Tunebot ([Interactive Audio Lab](https://interactiveaudiolab.github.io/resources/datasets/tunebot.html)) | Songs sung by users to a music search service | About 10,000 | Not stated | None written | Unclear | Real users; device not stated | Song title only, no notes | Form with email and purpose; form page opens |
| MTG-QBH (already used) ([Zenodo 1290712](https://zenodo.org/records/1290712)) | Sung queries | 118 recordings, 17 people | 0.22 GB | CC BY 4.0 | Yes / Yes | Basic **laptop microphone**, no clean-up | Song known, no score in the set | Direct |
| HumTrans (already used) ([Hugging Face](https://huggingface.co/datasets/dadinghh2/HumTrans)) | Hums with MIDI | 14,614 files, about 56 hours | not checked | **CC BY-NC 4.0** | **No** / Yes, non-commercial | 44.1 kHz | Yes | Direct |
| **MIR-QBSH** ([MIREX wiki](https://www.music-ir.org/mirex/wiki/2021:Query_by_Singing/Humming)) | Real people sing or hum known tunes, always from the start of the song | 4,431 recordings, 195 person folders, 48 MIDI tunes; pitch marked by hand | 0.14 GB: https://music-ir.org/evaluation/MIREX/data/qbsh/MIR-QBSH-corpus.tar.gz | **None found** | Unclear: ask first | **Low: 8 kHz, 8-bit**, about 8 seconds (two file headers read) | **Yes, MIDI** | Direct. Old mirlab.org address, still in older wiki pages, gives 404 |
| **IOACAS** ([MIREX wiki](https://www.music-ir.org/mirex/wiki/2021:Query_by_Singing/Humming)) | Sung and hummed queries, may start anywhere in the song | 759 recordings, 298 MIDI tunes | 0.15 GB: https://music-ir.org/evaluation/MIREX/data/qbsh/IOACAS_QBH_Corpus.tar.gz | **None found** | Unclear: ask first | 8 kHz, 16-bit (from its own readme) | **Yes, MIDI** | Direct. Old mirlab.org address gives 404 |
| MIR-1K ([Zenodo 3532216](https://zenodo.org/records/3532216)) | Karaoke singing, 19 mostly amateur singers, **and the same people reading the lyrics** | 1,000 clips, 133 minutes | - | None given | Unclear | Karaoke | Pitch curve only | Zenodo copy restricted; the mirlab.org address it names gives 404 |

**C. Singing by trained people, choir, or karaoke**

| Dataset | What it holds | Download | Licence | Commercial / Share | Tune known? | Access |
|---|---|---|---|---|---|---|
| PJS ([project page](https://sites.google.com/site/shinnosuketakamichi/research-topics/pjs_corpus)) | One Japanese singer, 100 short new songs, plus reading of the same words; 48 kHz, quiet room | 0.26 GB | CC BY-SA 4.0, page says free for commercial use | Yes / Yes, SA | **Yes**, MIDI + MusicXML | Direct (Google Drive page opens) |
| N20EMv2 ([Zenodo 10814703](https://zenodo.org/records/10814703)) | Singing audio + video, 10 data parts, note labels | 11.5 GB | CC BY-SA 4.0 | Yes / Yes, SA | Note labels; written score not verified | Direct |
| Children's Song Dataset, CSD ([Zenodo 4785016](https://zenodo.org/records/4785016)) | One professional singer, 100 songs in 2 keys = 200 recordings | 1.9 GB | CC BY-NC-SA 4.0 | No / Yes, NC-SA | Yes, MIDI (file list read) | Direct |
| JVS-MuSiC ([project page](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_music)) | 100 people all sing the same children's song, plus one other each; studio, 24 kHz; tuned versions included | 0.6 GB | Own terms: research, non-commercial, personal use; tags CC BY-SA | No without asking / **sharing not allowed** | Common song known ("Katatsumuri"); a corrected version exists per singer | Direct (Google Drive) |
| Lem singing corpus ([Hugging Face](https://huggingface.co/datasets/wik-wav/lem-singing-corpus)) | One singer, 9,089 short takes, 10 hours, note names | not verified | CC BY 4.0 | Yes / Yes | Yes, but voice-bank syllables, not songs | Direct |
| Dagstuhl ChoirSet ([Zenodo 4618287](https://zenodo.org/records/4618287)) | Amateur choir, 2 pieces, one close microphone per singer | 5.1 GB | CC BY-NC-SA 4.0 | No / Yes, NC-SA | Written choir pieces | Direct |
| Choral Singing Dataset ([Zenodo 2649950](https://zenodo.org/records/2649950)) | 16 choir singers, 3 pieces, own microphones | 1.1 GB | CC BY-NC 4.0 | No / Yes, NC | Yes, MIDI | Direct |
| ESMUC Choir ([Zenodo 5848990](https://zenodo.org/records/5848990)) | 12 voice students, 3 pieces, close + far microphones | 2.3 GB | CC BY-NC 4.0 | No / Yes, NC | Written pieces, corrected notes | Direct |
| DAMP-S-AG ([Zenodo 3596940](https://zenodo.org/records/3596940)) | **17,582 app users sing Amazing Grace on their phones**, with MIDI | 18.8 GB (over our limit) | [Smule research licence](https://zenodo.org/records/3596940/files/LICENSE.txt?download=1) | **No, and it may not be put into any product** / **No sharing** | **Yes** | Direct, but downloading means accepting the agreement |

- SingPAD / SingKT (19,893 sight-singing attempts) is **not usable as audio**: the published tables hold right/wrong marks and sheet IDs only — [GitHub readme](https://github.com/itec-hust/singKT-dataset); the Zenodo record holds only the paper — [Zenodo 12729828](https://zenodo.org/records/12729828)
- A Brazilian non-professional vocal quartet set with separate tracks and scores is described (114 audio files), but the paper's site did not answer, so its download address and licence are not verified — [SBCM 2017 paper](https://compmus.ime.usp.br/sbcm/2017/papers/sbcm-2017-24.pdf)

### Inferences
- For **testing** "did we recover the intended notes?", the CC0 imitation set is the cleanest: exact targets, many people, free licence. Its weakness is that it has random 5-note phrases, not songs, so it cannot test key or beat well.
- The Queen Mary set is the best for longer, song-like, unaccompanied singing with key drift. Use scores of only a few bars internally and avoid shipping the songs, because the songs are modern works.
- For the imitation set the people heard a model first, so "intended" means "asked to sing". Some errors may be memory errors, not voice errors.
- CHAD and Lyra-QBH are the best match for real phone hums, but both are non-commercial, so they are safer as test data than as training data for a product.
- **HumTrans, which we already use, is also CC BY-NC 4.0.** If the final version was trained on it, a commercial release needs permission or a model trained without it.
- MIR-QBSH is the closest open match to "real people, poor sound, known tune". Its 8-bit sound makes it a natural bad-recording test.

### Gaps
- MIR-QBSH and IOACAS: no licence was found on the wiki page or in the part of the archives that was read (only the first few MB). Ask the owners before using them in anything public. MIR-QBSH also holds lists that look like real names and student numbers, so do not copy or share those files.
- Tararira: no result at all.
- MTG-QBH: Zenodo says CC BY 4.0, but the older [UPF page](https://www.upf.edu/web/mtg/mtg-qbh) refused our request, so it could not be compared.
- No open children's singing set with a known tune was found (JaCRC has some children, in opera style). No open solfege or sight-singing audio set was found.
- Musical training of the people in the CC0 imitation set is not verified; read the paper before calling them "untrained".
- M4Singer, Opencpop, GTSinger and similar professional sets were seen only as Hugging Face tags; their own licence pages were not read, so they are left out of the table.

## Which datasets have phone or laptop recordings, or the same performance recorded clean and bad?

### Takeaway
SingBAP is the only open singing set found with phone, laptop and studio microphone running at the same time. For speech, the small DR-VCTK is the best commercial-safe choice; DAPS is well known but non-commercial.

### Cited Findings

| Dataset | What it holds | Download | Licence | Commercial / Share | Access |
|---|---|---|---|---|---|
| **SingBAP** ([Zenodo 20744738](https://zenodo.org/records/20744738)) | **Singing**, 14 people, iPhone + MacBook + studio microphone at once ([METHODS.md](https://zenodo.org/records/20744738/files/METHODS.md?download=1)) | 9.1 GB | CC BY 4.0 | Yes / Yes | Direct |
| Larynx Microphone Singer-Songwriter, LM-SSD ([Zenodo 20287765](https://zenodo.org/records/20287765)) | **Singing**, 4 amateur singers with guitar, over 3.5 hours; throat microphone and clean close microphone at once | 5.9 GB | CC BY 4.0 | Yes / Yes | Direct, 348 WAV (file list read) |
| DR-VCTK small ([Edinburgh DataShare](https://datashare.ed.ac.uk/handle/10283/3038)) | Speech, 30 speakers; clean speech played by a loudspeaker and re-recorded in offices with 8 microphones, 16 conditions | 1.67 GB | CC BY 4.0 ([README](https://datashare.ed.ac.uk/bitstreams/90b01fea-74c9-4b30-9f27-2801af3fe221/download)) | Yes / Yes | Direct |
| DR-VCTK full ([Zenodo 6680539](https://zenodo.org/records/6680539)) | Same idea, 109 speakers; laptop, tablet, phone | 76.5 GB (too big) | CC BY 4.0 | Yes / Yes | Direct |
| DAPS ([Zenodo 4660670](https://zenodo.org/records/4660670)) | Speech, 20 speakers, about 4.5 hours in 15 versions; phone and tablet in real rooms | 16.1 GB | CC BY-NC 4.0 | No / Yes, NC | Direct |
| MTG-QBH ([Zenodo 1290712](https://zenodo.org/records/1290712)) | Sung melodies on a basic laptop microphone; no clean pair | 0.22 GB | CC BY 4.0 | Yes / Yes | Direct |
| Song-speech ([Zenodo 10612357](https://zenodo.org/records/10612357)) | Songs, recited words, talking and instruments, about 75 people worldwide; no clean pair | 5.05 GB in 10 parts + 0.06 GB code | CC BY 4.0 | Yes / Yes | Direct |

### Inferences
- SingBAP was made in a studio, so it shows the effect of the **device**, not of a noisy home. To get realistic bad input, take the SingBAP phone track and add home noise and room echo from the sets below.
- LM-SSD is useful for "very muffled voice" but a throat microphone is not a normal bad phone recording.
- DR-VCTK is a loudspeaker played back, not a real mouth, and it is speech, so use it only for training the clean-up part.

### Gaps
- No set of **quiet**, **clipped (too loud)** or **noisy home singing with a clean pair** was found. These faults must be made from clean singing, or recorded by the team.
- Recording devices used in the Song-speech set were not verified.

## Which noise and room sets may be used in a commercial app?

### Takeaway
Safe core: MUSAN (noise part), CHiME-3 backgrounds, and FSD50K after removing its non-commercial clips. DEMAND is also usable, but its own text says share-alike; for rooms: the OpenSLR 28 pack, BUT ReverbDB and OK5. Do not use ESC-50, WHAM! or TAU in a commercial product.

### Cited Findings

**Noise**

| Dataset | What it holds | Download | Licence | Commercial? | Access |
|---|---|---|---|---|---|
| **DEMAND** ([Zenodo 1227121](https://zenodo.org/records/1227121)) | Real noise: kitchen, living room, washing, office, cafe, metro and others, 16 channels | 7.4 GB in total; about 0.1 GB per place at 16 kHz | **Two answers:** the record field says CC BY 4.0, but the page text and [DEMAND.pdf](https://zenodo.org/records/1227121/files/DEMAND.pdf?download=1) say CC BY-SA 3.0. Follow the stricter one | Yes, with share-alike | Direct, choose single places |
| **MUSAN** ([OpenSLR 17](https://www.openslr.org/17/)) | Noise, music, speech | 10.3 GB | CC BY 4.0 | Yes | Main link gave 503 today; [EU mirror](https://openslr.elda.org/resources/17/musan.tar.gz) answers |
| **CHiME-3 backgrounds** ([Zenodo 23571516](https://zenodo.org/records/23571516)) | Bus, cafe, street, walking areas, recorded with microphones on a tablet, 16 kHz | 5.8 GB | CC BY 4.0; uploaded in 2026 by the challenge's own organisers, text says commercial use is allowed | Yes | Direct |
| **FSD50K** ([Zenodo 4060432](https://zenodo.org/records/4060432)) | 51,197 sound clips, 200 kinds | about 24 GB (over our limit) | Per clip: 19,873 CC0, 23,506 CC BY, 6,041 CC BY-NC, 1,777 Sampling+ (both parts added) | Only CC0 and CC BY clips; the page also asks people with commercial plans to contact the authors | Direct; licence per clip is in the JSON files |
| QUT-NOISE ([QUT page](https://research.qut.edu.au/saivt/?p=667)) | Cafe, car, **home**, reverb, street | 5 parts, 1.4 to 1.7 GB each | CC BY-SA | Yes, with share-alike | Page opens; file links not tested. [Catalogue record](https://researchdata.edu.au/qut-noise-databases-protocols/674966) names SA version 3.0 but links to 4.0 |
| ESC-50 ([GitHub](https://github.com/karolpiczak/ESC-50)) | 2,000 clips of 5 seconds | not stated | CC BY-NC 3.0; its ESC-10 part is CC BY | **No**, only ESC-10 | Direct |
| WHAM! noise ([wham.whisper.ai](http://wham.whisper.ai/)) | About 82 hours, cafes, bars, parks | 17 GB | CC BY-NC 4.0 | **No** | Direct |
| TAU Urban Mobile (example: [2019 leaderboard set](https://zenodo.org/records/2673004)) | City places recorded on several devices | 1.4 GB (others 9 to 28 GB) | "Other (non-commercial)" on Zenodo | **No** | Direct |

**Room echo (impulse responses)**

| Dataset | What it holds | Download | Licence | Commercial? | Access |
|---|---|---|---|---|---|
| **OpenSLR 28, RIRS_NOISES** ([page](https://www.openslr.org/28/)) | Real and simulated rooms + noises, 16 kHz | 1.2 GB | Apache 2.0 | Yes | Main link 503 today; [EU mirror](https://openslr.elda.org/resources/28/rirs_noises.zip) answers |
| **BUT ReverbDB, RIR-only** ([page](https://speech.fit.vutbr.cz/software/but-speech-fit-reverb-database)) | 9 real rooms (offices, hotel room, stairs, halls) and their background noise | 8.7 GB | CC BY 4.0 | Yes | Direct |
| **OK5** ([Zenodo 18622201](https://zenodo.org/records/18622201)) | 25 real spaces, 70 responses at 1.5 to 3 m | 1.1 GB (0.54 GB without photos) | CC BY 4.0 | Yes | Direct |
| Arni ([Zenodo 6985104](https://zenodo.org/records/6985104)) | One test room in 5,342 settings, 132,037 responses | 50.9 GB in total, smallest part 4.3 GB | CC BY 4.0 | Yes | Direct |
| BBC Maida Vale ([Zenodo 10020866](https://zenodo.org/records/10020866)) | 2 music studios | 3.9 GB | CC BY 3.0 | Yes | Direct |
| MIT IR Survey ([page](https://mcdermottlab.mit.edu/Reverb/IR_Survey.html)) | About 270 daily-life places, 1.5 m distance: the most natural set | **0.012 GB** | **None written** on the page | Unclear: ask first | Direct |
| MB-RIRs ([Zenodo 17279819](https://zenodo.org/records/17279819)) | Simulated rooms; paper says the data is free to download | that record holds only the paper | paper CC BY 4.0; data not verified | not verified | Data address not found |
| OpenAIR ([site](https://www.openair.hosted.york.ac.uk/)) | Many halls and churches | varies | not verified; seems to differ per space | not verified | Site opens |

### Inferences
- The FSD50K totals were added by hand from the two lists on its page: CC0 14,959 + 4,914; BY 20,017 + 3,489; NC 4,616 + 1,425; Sampling+ 1,374 + 403.
- A small first pack under 10 GB: OpenSLR 28 (1.2 GB) + OK5 measurements (0.5 GB) + six DEMAND places at 16 kHz: `DKITCHEN`, `DLIVING`, `DWASHING`, `OOFFICE`, `PCAFETER`, `TMETRO` (about 0.6 GB). All allow commercial use. DEMAND asks for share-alike if we share the noise or a changed version of it; whether that reaches a trained model is not settled.
- MUSAN also holds speech and music. Use only its noise part unless we want people talking behind the singer.
- DEMAND and OpenSLR 28 are 16 kHz in the small versions. If the app works at 44.1 or 48 kHz, take the 48 kHz DEMAND files and BUT or OK5 rooms (check their rates first).

### Gaps
- OpenAIR and MB-RIRs data licences, MIT IR Survey terms.

## Which datasets have reading and singing by the same person, with an open licence?

### Takeaway
Several exist. For English, CantiSong is the easiest to get: it re-publishes part of the NHSS set with the owners' permission under CC BY 4.0, but confirm before commercial use. PJS (CC BY-SA) is the cleanest with a written score. The Zenodo "NUS-48E" copy says CC BY 4.0 but names no author, so do not trust that licence yet.

### Cited Findings

| Dataset | What it holds | Download | Licence | Commercial / Share | Tune known? | Access |
|---|---|---|---|---|---|---|
| **CantiSong** ([Zenodo 14590637](https://zenodo.org/records/14590637)) | 6 singers, 18 songs: 20 min speech, 43 min singing; the humming is **computer-made** from the pitch curve | 3.4 GB (mostly EEG brain data) | CC BY 4.0 on the record; NHSS owners gave permission "to redistribute them as part of this dataset" | **Confirm first**: NHSS itself is offered for "research activities" / Yes | MIDI, made from the singing by software and then corrected by hand (not the original score) | Direct, 54 WAV + 18 MIDI (file list read) |
| **PJS** ([page](https://sites.google.com/site/shinnosuketakamichi/research-topics/pjs_corpus)) | 1 person, 100 read + 100 sung sentences, Japanese | 0.26 GB | CC BY-SA 4.0 | Yes / Yes, SA | **Yes, true score** | Direct |
| **Song-speech** ([Zenodo 10612357](https://zenodo.org/records/10612357)) | About 75 people: song, same words recited, free talk ([paper](https://research.gold.ac.uk/36542/1/Ozaki_2024.pdf)) | 5.05 GB | CC BY 4.0 | Yes / Yes | No written score | Direct |
| Spoken and Sung Lyrics from Songs in Oral Tradition: [Naxi](https://zenodo.org/records/25421680), [Bai](https://zenodo.org/records/20434128), [Central Yi](https://zenodo.org/records/20569113), [Miao](https://zenodo.org/records/20234272) | Words and phrases spoken and sung in four minority languages of China | 1.9, 1.4, 3.8, 1.0 GB | CC BY-SA 4.0 | Yes / Yes, SA | No | Direct; same speaker for both versions not verified |
| RAVDESS ([Zenodo 1188976](https://zenodo.org/records/1188976)) | 24 actors, spoken and sung sentences, by emotion | 0.43 GB for the audio-only parts | CC BY-NC-SA 4.0 | No / Yes, NC-SA | not verified | Direct |
| CoVox ([OSF cgexn](https://osf.io/cgexn/)) | 22 trained singers, same material sung in 3 styles and spoken in 2; 1,320 samples ([news page](https://www.aesthetics.mpg.de/en/newsroom/news/news-article/article/covox-a-matched-vocal-dataset-for-comparing-singing-and-speech-styles.html)) | not verified | CC BY-NC-ND 4.0 on the [OSF record](https://api.osf.io/v2/nodes/cgexn/) (the institute's news page describes a share-alike licence instead) | No | not verified | OSF page opens |
| JVS-MuSiC + JVS ([page](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_music)) | 100 people, sung here and read in the JVS set | 0.6 GB for the singing | Research, non-commercial and personal use; no sharing | No / No | Common song | Direct |
| JSUT-song + JSUT ([page](https://sites.google.com/site/shinnosuketakamichi/publication/jsut-song)) | 1 person, 27 children's songs, about 25 min | 0.1 GB | Same kind of terms | No / No | Songs known; labels linked | Direct |
| NHSS ([page](https://hltnus.github.io/NHSSDatabase/)) | 10 singers, 100 songs, about 7 hours, English | not stated | none on page, "for research activities" | Unclear | not verified | No download link on the page |
| NUS-48E ([Zenodo 19595152](https://zenodo.org/records/19595152)) | 48 read + 48 sung recordings (file list read) | 1.1 GB | Record says CC BY 4.0, uploaded April 2026 **with no author named and no text** | **Doubtful** | No | Direct |
| Infant-directed speech and song corpus ([Zenodo 5525161](https://zenodo.org/records/5525161)) | 1,615 recordings, 21 societies | 5.6 or 5.8 GB | None given | Unclear | No | Direct |

### Inferences
- For "reading like speech" the most useful open mix is CantiSong + Song-speech + PJS: about 80 people in total. Song-speech and PJS allow commercial use; confirm CantiSong first.
- Song-speech is made of traditional songs in many languages, so it is good for "does this sound like speech or song?" but not for testing notes.
- Treat NUS-48E as before (research only) until its original owners confirm the new licence.

### Gaps
- The NUS-48E page of the original owners gave 404 at the address tried, so the original terms are not verified.

## What needs an email or agreement, and what can be downloaded today?

### Takeaway
All the best finds can be downloaded today without a login. Only Lyra-QBH, Tunebot and MIR-1K need a request, and DAMP-S-AG needs acceptance of a strict licence.

### Cited Findings
- **Direct today, commercial use allowed, under 10 GB:** the CC0 imitation set, Queen Mary solo singing, SingBAP (9.1 GB), LM-SSD, JaCRC (without SVAD files), PJS (share-alike), Song-speech, DR-VCTK small, DEMAND (treat as share-alike), CHiME-3 backgrounds, OpenSLR 28, BUT ReverbDB, OK5 — links and licences in the tables above
- **Direct today, but not for a commercial product:** CHAD hummings, CSD, Dagstuhl ChoirSet, Choral Singing Dataset, ESMUC, DAPS, ESC-50, WHAM!, TAU, RAVDESS, JVS-MuSiC, JSUT-song — links above
- **Direct today, but no written licence, so ask first:** [MIR-QBSH and IOACAS](https://www.music-ir.org/mirex/wiki/2021:Query_by_Singing/Humming), [Microsoft intended pitch](https://www.microsoft.com/en-us/research/?p=326648), [MIT IR Survey](https://mcdermottlab.mit.edu/Reverb/IR_Survey.html)
- **Direct today, licence to confirm for commercial use:** [CantiSong](https://zenodo.org/records/14590637)
- **Form or email:** [Lyra-QBH](https://lyracobar.y.qq.com/hum_dataset_eng.html) (link within 3 days), [Tunebot](https://interactiveaudiolab.github.io/resources/datasets/tunebot.html), [MIR-1K](https://zenodo.org/records/3532216) (restricted)
- **Agreement by downloading:** [DAMP-S-AG](https://zenodo.org/records/3596940/files/LICENSE.txt?download=1): no sharing, no use in any product
- **Dead or not answering today:** the mirlab.org addresses of MIR-QBSH, IOACAS and MIR-1K (404); code.soundsoftware.ac.uk (no answer); the main OpenSLR download links (503, but the EU mirror works)

### Inferences
Suggested first downloads, in order, about 12 GB without SingBAP, about 21 GB with it:
1. CC0 imitation set (3.4 GB) and Queen Mary singing (0.3 GB): **keep both as test data**, split by person, and decide the split before listening.
2. OpenSLR 28 (1.2 GB), OK5 measurements (0.5 GB), chosen DEMAND places (about 0.6 GB): to make bad recordings from good ones.
3. SingBAP (9.1 GB): real phone and laptop against studio microphone.
4. MIR-QBSH and IOACAS (0.3 GB together) as extra tests of poor sound with a known tune, after asking about the terms.
5. CantiSong (3.4 GB), PJS (0.3 GB), DR-VCTK small (1.7 GB): reading against singing, and device sound.

### Gaps
- "Link alive" means the page or the first bytes answered on 28 December 2026. Full downloads were not tried. For SingBAP the first bytes of the big file were served, but its file list was not read. The QUT-NOISE file links were not tested.
