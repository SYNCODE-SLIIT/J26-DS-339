# Datasets with half-spoken, speech-like, chanted, rapped or poorly sung solo voice

State: 27 December 2026. No dataset was downloaded. Only web pages, papers, licence files and file lists were read.

How checked: **[O]** = page, paper, licence file or repository record opened. **[S]** = seen only in a search result. Licence remarks marked "our reading" are not legal advice.

## Objective: which datasets exist, and which could train or test a detector of "parts without a clear tune"?

### Takeaway
No dataset found has all three things we need: one solo singer, half-spoken and sung parts inside the same recording, and time marks for where the tune is unclear. The nearest usable sets are Ozaki et al. 2024 (same person sings and recites the same lyrics, with f0 and onset marks), CoVox (same singers, same text, sung and spoken), and GTSinger (paired speech). MAVC100 has real time marks for speech and singing, but it has background music and is not half-spoken.

### Cited Findings

**Table A. Speech and song by the same person, or voice between the two**

| Dataset | Authors, year | People / size | Language | Voice type | Labels | Same person speaks and sings same text? | Licence | Access today | Check |
|---|---|---|---|---|---|---|---|---|---|
| [Many-voices recordings (OSF mzxc8)](https://osf.io/mzxc8/), [paper](https://research.gold.ac.uk/36542/1/Ozaki_2024.pdf) | Ozaki, Savage et al., 2024 | 75 people, 300 analysed recordings (305 files, about 4.7 GB) | 55 languages | Song, recited lyrics, spoken description, instrument | f0 files (272), hand-made onset and breath marks, text segments | **Yes** (song and recitation) | Conflict: OSF file says CC BY-NC; [Zenodo copy](https://zenodo.org/records/10612357) says CC BY 4.0 | Direct | [O] |
| [CoVox (OSF cgexn)](https://osf.io/cgexn/) | Bruder and Larrouy-Maestri, 2025 | 22 trained female singers, 1,320 clips; mean 9.6 s sung, 5.4 s spoken | Brazilian Portuguese | Lullaby, pop, opera, adult-directed and infant-directed speech; lyrics or "lu" | Style label, acoustic measures, listener style recognition (about 2.9 h in all, our calculation) | **Yes** (lyrics version) | CC BY-NC-ND 4.0 on OSF | Direct | [O] |
| [Gerhard speech/song corpus (thesis)](https://www2.cs.uregina.ca/~gerhard/publications/dbg-final-thesis.pdf) | David Gerhard, corpus ratings 2001 | 847 clips: 615 solicited (550 from 50 lab subjects) and 232 from films and other media; about 5 s each when solicited | 90.3% English | Speech, song and **intermediate** | 48 listeners; 1 (pure speech) to 5 (pure singing), whole clip | **Yes** for two song lines | None found; 232 clips come mostly from copyrighted media | **Not found online**: [published address](http://www.cs.sfu.ca/speech) fails (404; https gives 403); ask the author | [O] |
| [NUS-48E, mirror](https://huggingface.co/datasets/guey-khala-mari/NUS-48E) | Duan et al., 2013 | 12 people, 48 songs, 168 min (54 read, 114 sung) | English | Read and sung | Hand-made phone times | **Yes** | Research use only | Direct (mirror and Google Drive) | [O] |
| [NHSS](https://hltnus.github.io/NHSSDatabase) | Sharma et al., 2020/2021 | 10 singers, 100 songs, 7 h | English | Read and sung | Hand-made utterance and word times | **Yes** | Research only, signed licence | **Request by email** | [O] |
| [GTSinger](https://huggingface.co/datasets/AaronZ345/GTSinger) | Zhang et al., 2024 | 20 skilled singers, 80.59 h sung and 16.16 h paired speech | 9 languages | Studio singing and speech | Phone times, scores, technique, style | **Yes** (paired speech) | CC BY-NC-SA 4.0 plus agreement text | Direct | [O] |
| [JVS-MuSiC](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_music) | Tamaru, Takamichi et al., 2020 | 100 people, 2 children's songs each | Japanese | Sung; speech is in separate JVS corpus | Key and tempo, singer similarity, Melodyne files | Same person, **not same text** | Audio: academic, non-commercial and personal use; tags CC BY-SA 4.0; no redistribution | Direct (Google Drive) | [O] |
| [MIR-1K](https://zenodo.org/records/3532216) | Hsu and Jang, year not on the record | 19 mostly amateur singers, 1,000 clips, 133 min | Chinese | Karaoke singing, plus speech of the lyrics | Pitch curve, unvoiced type, vocal/non-vocal, lyrics | **Yes** | No licence text found | [Original zip](http://mirlab.org/dataset/public/MIR-1K.zip) answers (1.0 GB); Zenodo copy is restricted | [O] |
| [Spoken and Sung Lyrics, Naxi](https://zenodo.org/records/25421680), also [Bai](https://zenodo.org/records/20434128), [Yi](https://zenodo.org/records/20569113), [Miao](https://zenodo.org/records/20234272) | Lijuan Qian et al., 2026 | Naxi has items 1-1351; Bai items 1-1574. Naxi names 10 audio contributors | Minority languages of China | Spoken and sung words and phrases | Text, phonetic alphabet, translation; no pitch labels seen | Same text. Same person: Bai audio is credited to one person (Sen Yang); Naxi **not confirmed** | CC BY-SA 4.0 | Direct | [O] Naxi, Bai; Yi and Miao title and licence only |
| [RAVDESS](https://zenodo.org/records/1188976) | Livingstone and Russo, 2018 | 24 professional actors (song files for 23) | English | Acted emotional speech and song | Emotion, strength; no notes seen | **Yes**: two fixed sentences, spoken and sung | CC BY-NC-SA 4.0 | Direct | [O] |
| [VocalSet](https://zenodo.org/records/1442513), [paper](https://zenodo.org/records/1492453) | Wilkins et al., 2018 | 20 professional singers, 10.1 h | Mainly vowels; excerpt languages not checked | Many singing techniques, plus a **"spoken" excerpt** class | Technique, vowel, singer | Spoken and sung excerpts are included; exact pairing not checked | CC BY 4.0 | Direct | [O] |
| [Human vocalization corpus](https://zenodo.org/records/5525161) | Hilton, Moser, Mehr, 2020/2022 | [410 people](https://pure.psu.edu/en/publications/acoustic-regularities-in-infant-directed-speech-and-song-across-c/), 1,615 recordings, 21 societies | Many | Infant- and adult-directed speech and song | Type of whole recording; silence marks | Same person usually gives several types; same text not stated | **No licence in the record** | Direct (5.6 GB raw) | [O]; people count [S] |
| [Beyond speech corpus (OSF a6bw5)](https://osf.io/a6bw5/), [paper](https://eprints.chi.ac.uk/id/eprint/7233/1/Anikin%20et%20al.2023.pdf) | Anikin et al., 2023 | 1,745 clips, 2 h 17 min; 160 singing clips | 23 languages for speech | Speech, oratory, chant, singing, throat singing, cries | Type, hand-corrected f0 | No | No licence set on OSF | Part direct; copyrighted audio on request | [O] |

**Table B. Amateur, weak or hummed singing**

| Dataset | Authors, year | People / size | Voice type | Labels | Licence | Access today | Check | Language | Same person speaks and sings same text? |
|---|---|---|---|---|---|---|---|---|---|
| [M3](https://zenodo.org/records/8332078), [paper](https://arxiv.org/html/2602.06917) | Jaiswal, Arora et al., 2023 | 2 teachers and their beginners; 501 learner files (5.4 h), 155 teacher files (1.8 h) | Beginners copying Indian art music lessons | **Start and end time of each mistake**: frequency, amplitude, pronunciation, timing, other | CC BY 4.0 | Direct | [O] | Not stated (Indian art music) | No |
| [MTG-QBH](https://zenodo.org/records/1290712) | Salamon, Serrà, Gómez, 2012 | 17 people, from no experience to amateur; 118 recordings, mean 26.8 s | Sung from memory, no backing, laptop microphone, lyrics optional | Song identity; no note labels seen | CC BY 4.0 | Direct | [O] | Not stated | No |
| [Tararira QBH](https://zenodo.org/records/24750005) | Rocamora et al., 2014 | 10 singers, 106 queries of Beatles songs | Sung queries | Song identity, melody database | CC BY 4.0 | Direct | [O] | Not stated | No |
| [vocadito](https://zenodo.org/records/5578807) | Bittner et al., 2021 | 40 clips, 7 languages, mixed training | Solo singing, varied devices | f0, notes by two annotators, lyrics | CC BY 4.0 | Direct | [O] | 7 languages | No |
| [HumTrans](https://huggingface.co/datasets/dadinghh2/HumTrans) | Liu et al., 2023 | [10 students](https://arxiv.org/abs/2309.09623), music majors or players; 56.22 h, 14,614 files | Humming | Target MIDI | CC BY-NC 4.0 | Direct | [O] | Humming; songs from several languages | No |
| [Lyra-QBH](https://lyracobar.y.qq.com/hum_dataset_eng.html) | Tencent Music Lyra Lab | 97 people, 1,005 clips of about 10 s | Phone humming, mostly no lyrics | Song identity | Non-commercial only | Request form | [O]; form [S] | Mostly no words | No |
| IOACAS QBH | Institute of Acoustics, CAS | not confirmed | Sung and hummed queries | not confirmed | None found | [Zip answers](http://mirlab.org/dataset/public/IOACAS_QBH.zip) (147 MB) | Link header only | Not confirmed | Not confirmed |
| [SQC, early Jang query corpus](https://archives.ismir.net/ismir2005/paper/000064.pdf) | Jang, Hsu, Lee, 2005 | 64 people, 1,460 clips of 8 s, 38 children's songs, 8 kHz | Singing and humming | Hand-labelled pitch | Not stated | A later corpus file, [MIR-QBSH.zip](http://mirlab.org/dataset/public/MIR-QBSH.zip), answers (145 MB); contents not checked | [O] paper; link header only | Not stated | No |
| [DAMP-S-AG, Amazing Grace](https://zenodo.org/records/3596940) | Smule, 2015 | 17,582 performances by different app users | Phone karaoke | Shared melody MIDI | Smule research agreement | **Direct** (18.8 GB) | [O] | English song | No |
| [Sing! 300x30x2 (DAMP-MVP)](https://zenodo.org/records/2747436) | Smule, 2018 | [18,676 performances](https://eprints.whiterose.ac.uk/221010/1/dabike19_interspeech.pdf); **popular** singers, not weak ones | Karaoke, 30 countries | Lyrics, metadata | Smule research agreement | Zenodo: restricted, request. [Stanford page](https://ccrma.stanford.edu/damp): vocal sets no longer available there | [O]; count [S] | Many | No |
| [VocalVerse human labels](https://huggingface.co/karl-wang/QwenFeat-Vocal-Score) | Wang et al., 2025 | About 1,000 clips; these are the **top 10%** of a 10,000-clip set | A cappella recordings | 5 lay ratings each of overall liking; teacher scores and comments | CC BY-NC-ND 4.0 for project; audio repository has no licence tag | Direct | [O] | Not checked | No |
| [SingMOS-Pro](https://huggingface.co/datasets/TangRain/SingMOS-Pro) | Tang et al., 2025 | 7,981 clips, 11.15 h, Chinese and Japanese | [Mostly machine-made singing](https://arxiv.org/pdf/2510.01812); 578 clips are real | Overall score; lyrics and melody scores on 4,155 clips | CC BY 4.0 | Direct | [O] | Chinese, Japanese | No |
| [PopBuTFy](https://github.com/MoonInTheRiver/NeuralSVB) | Liu et al., 2022 | not checked | Amateur and professional versions of songs (pairing by the same singer is from memory, not checked) | Text | CC BY-NC-SA 4.0 | Email request from official address | [O] README and form | Chinese and English mentioned for the project; not checked for this set | No speech |
| [CSD](https://zenodo.org/records/4916302) | Choi et al., 2021 | **1 professional adult**, 200 recordings of children's songs | Clean plain singing | MIDI, notes, lyrics | CC BY-NC-SA 4.0 | Direct | [O] | Korean, English | No |

**Table C. Time marks, rap and a cappella from the internet**

| Dataset | Authors, year | Size | Content | Labels | Licence | Access today | Check | Language | Same person speaks and sings same text? |
|---|---|---|---|---|---|---|---|---|---|
| [MAVC100](https://zenodo.org/records/6191248) | Hou et al., 2021 | 100 min | Live music video streams, **with [background music and sometimes other voices](https://arxiv.org/abs/2010.14168)**; not clean solo voice | **Start and end times**: speech, singing, silence; one label set covers only the main performer | CC BY 4.0 | Direct (775 MB) | [O] | Not stated | Not stated |
| [AVASpeech-SMAD](https://github.com/biboamy/AVASpeech_Music_Labels) | Hung et al., 2021 | YouTube film clips | Speech and music, not solo voice | Times for speech and music. **Singing with lyrics counts as both**, so it cannot separate the two | No licence seen in README | Labels direct; audio from YouTube | [O] | Several; not checked | No |
| [UniVocal code-switching set](https://arxiv.org/html/2606.01677) | Shi et al., 2026 | 11,769 samples, 261.9 h, **machine-made**; about 30 min real internet recordings | Speech that turns into singing | Paper does not describe time marks | No dataset licence stated | **Not released**: [repository](https://github.com/FunAudioLLM/FunResearch/tree/main/UniVocal) says "Coming Soon" | [O] | Not stated | Machine voices |
| [RapBank](https://arxiv.org/html/2408.15474v1) | Ning et al., 2024 | 92,371 songs, 5,586 h, 84 languages | Rap from YouTube, vocals separated by software | Whisper lyrics, quality scores; no pitch | None stated | [Repository README](https://github.com/NZqian/RapBank) holds only a title; a [processed copy](https://huggingface.co/datasets/andybi7676/rap) needs approval | [O] | 84 languages | No |
| [RapVerse](https://arxiv.org/pdf/2405.20336) | Chen et al., 2024 | About 108 h rap vocals | English rap | Lyrics | not checked | not checked | [S] | English | No |
| [Singing/rap snippets](https://zenodo.org/records/1417089) | Gärtner, 2010 | 62 songs, 60 artists; 815 rap and 584 singing snippets of 3 s | Commercial hip-hop and R&B a cappella | Rap or singing | Commercial recordings | No audio release found | [O] paper | English | No |
| [Acappella](https://ipcv.github.io/Acappella) | Montesinos et al., 2021 | 1,493 videos, about 46 h | Solo singing on YouTube | Language, gender | Page says CC BY 4.0, but video owners keep copyright | Video list only; videos can vanish | [O] size; licence [S] | 4 groups, English and others | No |
| [ACappellaSet](https://neurips.cc/virtual/2025/123758) | authors not checked, 2025 | 55 songs | Professional group singing | For source separation | "other" on Hugging Face | Manual approval | [S], gate [O] | Multilingual | No |

### Inferences
Best fit for our work, in order:
1. **Ozaki et al.** First choice. It has real people, song and recitation of the same words, and f0 and onset marks. Use CC BY-NC terms, the stricter of the two.
2. **CoVox.** Good clean test of sung against spoken, but the singers are trained women.
3. **GTSinger and NUS-48E.** Training material, English included. Both have clear speech and clear singing only. VocalSet's "spoken" excerpts could be added if already on disk.
4. **MAVC100.** Only for a side check that a detector finds the time of a change. It has background music, so a poor score may come from the music and not from the detector. It must not be the main solo-voice test.
5. **M3.** Real beginners with times of mistakes. A wrong pitch is not the same as no clear pitch, and the material is Indian art music.
6. **MTG-QBH and vocadito.** Real mixed-ability voices for a false-alarm test: does the detector wrongly mark weak but real singing?
7. **Gerhard corpus.** The best match in idea. Write to him; the published web address does not work.

- A detector trained on clear speech against clear singing has not been shown to work on half-spoken singing. That needs its own test set with human ratings.
- Joining speech and singing clips from the same person would give free time marks. It would also add cut marks a model can cheat on, so it may be used for training but not as the final proof.

### Gaps
- PopBuTFy size, RapVerse access, and IOACAS people and label counts were not checked.
- NUS SLS: only the NHSS paper's description was found. No release page was found.

## Intermediate vocalisations: what exists?

### Takeaway
Only one corpus found was built for voice "somewhere between speaking and singing" with listener ratings: David Gerhard's. It was not found online: its published address fails, and the archive could not be fully checked. The brief's "UTSA/Weiss" credit was not supported by our search.

### Cited Findings
- Gerhard asked 50 people for 11 clips each. Prompt 9 was a sentence about last weekend "using a voice which is somewhere between singing and speaking". Prompt 10 was "Why is the sky blue?" in the same kind of voice. This gave 100 intermediate clips. — [Gerhard thesis, chapter 2](https://www2.cs.uregina.ca/~gerhard/publications/dbg-final-thesis.pdf)
- 48 listeners rated from 1 (pure speech) to 5 (pure singing). They disagreed most near 3.5. — [Gerhard thesis](https://www2.cs.uregina.ca/~gerhard/publications/dbg-final-thesis.pdf)
- The thesis gives an address for the whole corpus with ratings. On 27 December 2026 the http address gave 404 and the https address gave 403. — [Published address](http://www.cs.sfu.ca/speech)
- A 2003 archive copy redirects to www.cs.sfu.ca/research/groups/NLL/dbg/corpus. — [Archive](https://web.archive.org/web/20030502175231/http://www.cs.sfu.ca:80/speech)
- His current home page showed no corpus link. — [Gerhard home page](https://www2.cs.uregina.ca/~gerhard/)
- Ozaki et al. recorded singing, recitation of the sung lyrics, spoken description and an instrument. The authors say recitation may be closer to poetry than to natural speech. — [Ozaki et al. 2024](https://research.gold.ac.uk/36542/1/Ozaki_2024.pdf)
- The Ozaki supplementary recordings include Savage performing the rap "Forgot About Dre" as song, recitation and description. — [OSF file list](https://osf.io/mzxc8/)
- Sprechgesang: Merrill and Larrouy-Maestri had listeners rate 20 commercial recordings (1940 to about 2010) of Pierrot lunaire No. 7. Excerpts were 35-55 s, with flute behind the voice. — [Frontiers in Psychology 2017](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2017.01108/pdf)
- Gärtner reported over 91% accuracy for rap against singing on 3 s solo-voice snippets. — [ISMIR 2010](https://zenodo.org/records/1417089)
- Anikin et al. include chants and "unconventional singing", but only 160 singing clips in total. — [iScience 2023](https://eprints.chi.ac.uk/id/eprint/7233/1/Anikin%20et%20al.2023.pdf)

### Inferences
- Gerhard's prompts and 1-to-5 scale can be reused, with credit, to make a small modern set. That would fill a real gap in public data.
- Rating disagreement in the middle means our detector should give a score, not a hard yes or no.

### Gaps
- The Internet Archive was offline when we followed the redirect to Gerhard's corpus folder. Try that address again; the clips may be saved there.
- No open Pierrot lunaire audio set with pitch or speech/singing labels was found.
- No open rap set with checked pitch labels was found.

## Amateur or poor singing: what exists?

### Takeaway
Weak singing exists in several open sets, but almost none says where the singing goes wrong. M3 is the exception. No open audio set of tested "poor-pitch singers" was found.

### Cited Findings
- M3 learners had no formal training. Each mistake has a start time, an end time and a type. — [M3 paper](https://arxiv.org/html/2602.06917); [M3 record, CC BY 4.0](https://zenodo.org/records/8332078)
- MTG-QBH people had experience from "none at all to amateur", sang without a reference tone, and could sing with or without lyrics. — [MTG-QBH](https://zenodo.org/records/1290712)
- Research defines poor-pitch singers as the 10-15% who miss by a semitone or more on average. — [Pfordresher and Brown 2007](https://www.acsu.buffalo.edu/~pqp/pdfs/Pfordresher&Brown_2007_MP.pdf) [S]
- A 2024 thesis collected 1,539 performances from 1,193 children in China. Public audio was not shown. — [Can Lu, UCL](https://discovery.ucl.ac.uk/id/eprint/10189552/1/Can_Lu_Can%20Lu%27s%20thesis%20FINAL%2020032024.pdf) [S]
- CSD is children's songs sung by one adult professional, not children singing. — [CSD](https://zenodo.org/records/4916302)

### Inferences
- SingMOS-Pro is a poor match: its scores mostly judge machine-made voices.
- The public VocalVerse part is also a poor match, because only the top 10% was released.
- DAMP-S-AG is the largest direct source of ordinary singers on one known melody. Its terms are strict: see below.

### Gaps
- No open recordings of children singing with pitch labels were found.
- Whether any singer in these sets drifts into speech was not checked. That needs listening.

## Same person speaking and singing: which sets?

### Takeaway
At least seven sets have the same person giving the same words both ways: Ozaki, CoVox, NUS-48E, NHSS, GTSinger, MIR-1K and RAVDESS. NHSS needs a signed form; the others can be reached directly. Gerhard's corpus also has it, but is offline.

### Cited Findings
- NHSS is "strictly for research purposes only". Fill in the licence and email Bidisha Sharma and Haizhou Li. — [NHSS download page](https://hltnus.github.io/NHSSDatabase/download.html)
- NHSS grew from the earlier SLS set, which had no hand-made labels. The NHSS table lists SLS as 90 songs and 560 min, while its text says 100 songs. — [NHSS paper](https://arxiv.org/pdf/2012.00337v2)
- NUS-48E is shared "solely for research purposes". — [NUS-48E README](https://huggingface.co/datasets/guey-khala-mari/NUS-48E/raw/main/corpus/README.txt)
- MIR-1K includes "speech recordings of the lyrics by the same person who sang the songs". — [MIR-1K record](https://zenodo.org/records/3532216)
- JVS-MuSiC singers' speech is in the separate JVS corpus. — [JVS-MuSiC](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_music)

### Inferences
- PopBuTFy pairs amateur and professional singing. It is not a speech and singing set.

### Gaps
- The full NHSS licence form was not read.
- For GTSinger, "paired speech" is taken from its dataset card; the files were not checked.
- Whether VocalSet's spoken excerpts match its sung excerpts word for word was not checked.

## Time marks for sung and spoken parts in one recording: is there any set?

### Takeaway
MAVC100 is the only open set found with real start and end times for both speech and singing, but it is live streams with background music. No set marks half-spoken parts.

### Cited Findings
- MAVC100 has two label sets: one for all voices, one for only the main performer. Unmarked time counts as "others". — [MAVC100](https://zenodo.org/records/6191248)
- UniVocal's paper says code and data are released, but its repository has only a README and the paper, with an unticked "coming" list. — [Paper](https://arxiv.org/html/2606.01677); [repository](https://github.com/FunAudioLLM/FunResearch/tree/main/UniVocal)
- UniVocal scored F1 0.201 on real recordings and 0.730 after explicit cue words were added. — [UniVocal](https://arxiv.org/html/2606.01677)
- A 2025 paper on speech detection with singing present built a mixed test set: 34.7% speech, 23.4% singing, 8.1% both at once. It is mixed from separate sources. — [arXiv 2512.09713](https://arxiv.org/html/2512.09713) [S]

### Inferences
- The missing public resource is a small set of real people drifting between speech and singing, with time marks by two or more listeners. Making one could be a contribution, if a wider search still finds none.

### Gaps
- No musical-theatre set with sung and spoken time marks was found. This was a limited search, so one may exist.

## Licence: can each be used in a student thesis and a published paper?

### Takeaway
All sets with a clear licence below allow non-commercial research, and none was seen to forbid publishing results. The limits are mostly on sharing audio and on use in a commercial app. Several sets have no clear licence and need an email first, including MIR-1K and Hilton/Moser.

### Cited Findings

| Licence group | Datasets | Thesis and paper (our reading) | Watch out |
|---|---|---|---|
| CC BY 4.0 | MTG-QBH, Tararira, vocadito, M3, MAVC100, SingMOS-Pro, VocalSet | Yes, with credit | None special |
| CC BY-SA 4.0 | Spoken and Sung Lyrics (Naxi, Bai, Yi, Miao) | Yes, with credit | Shared changed versions keep the same licence |
| CC BY-NC or BY-NC-SA | Ozaki (OSF terms), HumTrans, GTSinger, PopBuTFy, CSD, RAVDESS | Yes, non-commercial, with credit | Not for a paid app. A model trained on it may be affected; ask if the app is to be sold |
| CC BY-NC-ND | CoVox, VocalVerse | Yes for analysis and results | Do not share edited or joined clips |
| Research-only terms | NUS-48E, NHSS, JVS-MuSiC, Lyra-QBH | Yes | JVS-MuSiC forbids redistribution, but allows about three sample files on a web page |
| Smule agreement | DAMP-S-AG, Sing! 300x30x2 | Yes, with the required credit line | See below |
| No clear licence found | MIR-1K, Hilton/Moser, Anikin, IOACAS, SQC and MIR-QBSH, AVASpeech-SMAD, UniVocal | **Ask the authors** and keep the reply | Hilton contact emails are on the record |
| Copyrighted sources | RapBank, Acappella, Gärtner snippets, Pierrot recordings, Gerhard's film clips | Uncertain | Do not share audio |
| Terms not read | RapVerse, ACappellaSet ("other", approval needed) | Not known | Read the terms before any use |

- Smule terms allow research and education use. They forbid using the data in "any product or application", sharing it, or making derivatives of it. They require a set credit line in publications. — [DAMP-S-AG licence](https://zenodo.org/records/3596940/files/LICENSE.txt)
- The OSF licence file for Ozaki says "All audio and movie files are licensed under CC BY-NC". The Zenodo record says CC BY 4.0. — [OSF](https://osf.io/mzxc8/); [Zenodo](https://zenodo.org/records/10612357)
- CoVox: OSF says CC BY-NC-ND 4.0. Press text describes share-alike terms instead. — [OSF](https://osf.io/cgexn/); [press text](https://nachrichten.idw-online.de/2025/05/13/covox-a-matched-vocal-dataset-for-comparing-singing-and-speech-styles) [S]
- GTSinger adds a promise to protect its authors from legal claims, and a statement that you may sign for your employer. — [GTSinger licence](https://huggingface.co/datasets/AaronZ345/GTSinger/raw/main/dataset_license.md)

### Inferences
- Avoid Smule data for anything that goes into the app.
- Safest start for solo voice: Ozaki, M3, MTG-QBH and vocadito. All are direct downloads with a written licence.

### Gaps
- University rules on data with real voices were not checked.
