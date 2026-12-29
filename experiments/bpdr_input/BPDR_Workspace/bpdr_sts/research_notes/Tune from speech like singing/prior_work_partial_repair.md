# Prior work: finding unclear parts of a sung recording and asking for a small extra input

Date of search: 27 December 2026. "The idea" means: the system finds the parts of a sung recording with no clear tune, asks the user to hum only those parts, aligns each hum to its gap, and joins it into the first recording.

How each source was checked:
- **[FULL]** = I opened the paper or patent text and read the relevant passages.
- **[PAGE]** = I opened the abstract or patent page, or read it through a page reader that summarises. Not every page was read to the end.
- **[SEARCH]** = seen only in a search result. Open it before citing.

## Has anyone located segments with no reliable melody in one vocal recording and asked for a partial re-recording?

### Takeaway
Each main step already exists somewhere. An AIST system (VocaRefiner, 2013) lets a singer re-sing one part and put the pitch of a HUMMED take into an earlier sung take. A Huawei karaoke patent (2013) marks lines that score too low and lets the user re-sing and replace them. I did not find one system that does the whole chain without a reference song, but "hum pitch joined into an earlier sung take" must not be claimed as new.

### Cited Findings

**A. Closest work on joining a hum into a sung take**
- **"VocaRefiner: An Interactive Singing Recording System with Integration of Multiple Singing Recordings"**, Tomoyasu Nakano and Masataka Goto, Sound and Music Computing Conference (SMC) 2013. [FULL]
  - What it does: the singer clicks a word in the lyrics to record again from that word. Takes are aligned to the lyrics by phonemes. Each take is split into F0, power and spectral envelope, and the user picks each element from different takes, phoneme by phoneme. The paper mentions the case "when a singer chose to hum the melody instead of sing the lyrics", where alignment errors must be repaired. It also says takes with good lyrics but wrong pitch, and takes with right pitch but wrong lyrics, can both be used. — [SMC 2013 PDF](https://staff.aist.go.jp/m.goto/PAPER/SMC2013nakano.pdf)
  - Difference: the user, not the system, decides which part is bad. It needs an existing song with lyrics and accompaniment that are already time-aligned. Pitch transfer is chosen by hand.
  - Evaluation: the paper reports F0 estimation accuracy; my text search of the paper found no user study. — [SMC 2013 PDF](https://staff.aist.go.jp/m.goto/PAPER/SMC2013nakano.pdf)
- **US 9,595,256 B2, "System and method for singing synthesis"**, Nakano and Goto, AIST, priority 4 December 2012, granted 2017. This is the VocaRefiner patent. [FULL for the description passages quoted and claim 1]
  - Exact words: "the pitch obtained from the humming vocal without lyrics can be integrated into the vocal once sung"; the singer can "re-sing a part of the song that he/she does not like". The worked example records a normal vocal first, then a "Lalala" hum as the second vocal, then takes power and timbre from the first and pitch from the second. — [Google Patents](https://patents.google.com/patent/US9595256B2/en)
  - Claim 1 needs stored lyrics aligned with a music audio signal, and a section that allows a USER to select pitch, power and timbre. The automatic rule is only "use the last sung take". — [Google Patents](https://patents.google.com/patent/US9595256B2/en)
  - Google Patents lists it as "Expired - Fee Related" (Google's own assumption, not a legal finding). — [Google Patents](https://patents.google.com/patent/US9595256B2/en)

**B. Closest work on the system finding weak parts and the user re-singing them**
- **CN 103165119 B, "K歌方法及系统" (Karaoke method and system)**, Tian Weifeng, Dong Yu, Zhao Xiangyu, Huawei, filed 31 January 2013, granted 2015. [FULL for the main claims, in Chinese]
  - What it does: scores each line; when a line is below a preset value it is marked on the progress bar; in practice mode the user can jump to the mark and sing it again; if the new line scores higher, the recorded line may be replaced. An auto-return mode (自动回退模式) is started by the SYSTEM: when a line scores below the preset value it pauses, goes back to before that line, and plays the original as a guide. — [Google Patents](https://patents.google.com/patent/CN103165119B/zh)
  - Difference: weak means "far from the ORIGINAL singer" in pitch and rhythm (plus technique and emotion scores). So it needs a known song. It has a "humming scoring unit" (哼唱评分单元, also in claim 4), but this is only the name of the part that scores the user's voice against the original singer ("提取用户与原唱的音准、节奏、音量和音色特征，进行对比分析"). I found no passage that asks for a hum in place of a weak line, or takes pitch from a hum. I found no speech-like case. The page reader reported no splicing method. Listed as expired for unpaid fees. — [Google Patents](https://patents.google.com/patent/CN103165119B/zh)
- **WeSing / 全民K歌 (Tencent) "片段编辑" (segment edit)**: shows a score for every line and lets the user re-record any single line. From a 2021 product review, not Tencent documentation. [PAGE] — [Tencent News review](https://news.qq.com/rain/a/20210202A03GBL00)
  - Difference: known songs with a reference; the user picks the line.
- **JP 4053387 B2, "Karaoke device, scoring result display device"**, Kamiya, Tachibana, Moriai, Nakajima, Sekizawa; Yamaha and Daiichikosho, priority 13 September 2002. Rewind jumps to the nearest section that failed the pitch score, starts 3 seconds before it, and scores it again. [PAGE] — [Google Patents](https://patents.google.com/patent/JP4053387B2/en)
  - Difference: replaces scores, not recorded audio; needs a guide melody.
- **US 2019/0304327 A1, "Singing practice device, singing practice method, and storage medium"** (singing tutor), Masaru Setoguchi, Casio, priority 2018 (abandoned). Claim 1: stored accompaniment and vocal data; the accompaniment stops if the user does not sing the segment. Claims 2 and 3 also check the sung letter and play the correct vocal if it is wrong. A pitch-match version is described too [SEARCH]. A word search of the text found no step that replaces recorded audio. [FULL for claims 1 to 3] — [Google Patents](https://patents.google.com/patent/US20190304327A1/en)
- **JP 7325914 (Daiichikosho karaoke)**: finds phrases with low scores and tells the singer they may have learned them wrongly. [SEARCH; the Google Patents page could not be opened] — [IP Force](https://ipforce.jp/patent-jp-P_B1-7325914/page-b)
- **US 2006/0246407 A1, "System and Method for Grading Singing Data"**, Kang and Park, Nayio Media, priority 2005 (abandoned). A phrase "chosen by the user" is performed and graded again. [PAGE] — [Google Patents](https://patents.google.com/patent/US20060246407A1/en)
- **US 9,847,078 B2, "Music performance system and method thereof"**, Nayak, Adavanne, Rao P., Pant, Kini, Rao V.; Sensibol, priority 2014. Scores each vocal segment and CORRECTS low-scoring segments with signal processing. It does not ask the user to sing again. [PAGE] — [Google Patents](https://patents.google.com/patent/US9847078B2/en)
- **US 10,943,574 B2, "Non-linear media segment capture and edit platform"**, Steinwedel, Slobodien, Smith, Cook; Smule, priority 2018. The user scrubs to a point and captures "a media segment to replace at least a portion of a previously captured media segment". No automatic finding of poor parts was found on the page. [PAGE] — [Google Patents](https://patents.google.com/patent/US10943574B2/en)
- **JP 7667483 B2, "Information processing device, video compositing method..."**, Onozato and others, Mixi, priority 2018. The user picks the point from which to record again. [PAGE] — [Google Patents](https://patents.google.com/patent/JP7667483B2/en)

**C. The full loop, but for speech**
- **US 10,922,484 B1, "Error detection in human voice recordings of manuscripts"**, Pereira and others, Amazon, priority 28 June 2018, listed active. [FULL for the quoted passage; claims read through page reader]
  - If "a particular section of the recording has a level of defects that meets the severity threshold, the narrator module 220 may prompt the narrator to re-record that particular section". This prompt by threshold is in the DESCRIPTION. The claims are narrower: claim 1 decides to re-record "based at least in part on the user input" (the user accepts a marked defect), and claim 10 adds the prompt to re-record. The new part is inserted (also description) if its volume and tone match the parts around it; otherwise the narrator is asked again. — [Google Patents](https://patents.google.com/patent/US10922484B1/en)
  - Difference: audiobook speech checked against a known script. The page reader found no mention of singing or music. This is the closest match to the overall loop of find, ask, check and join.
- **"Capture-Time Feedback for Recording Scripted Narration" (Narration Coach)**, Steve Rubin, Floraine Berthouzoz, Gautham J. Mysore, Maneesh Agrawala, ACM UIST 2015. [FULL for relevant passages]
  - Lines with problems are shown in a different colour, the user records only those lines again, and the system picks the best take per line automatically and joins them with room tone. — [Paper PDF](http://vis.berkeley.edu/papers/narrationcoach/narrationcoach.pdf)
  - A participant said recording line by line "didn't invalidate an entire recording session if I stumbled over one word". Small pilot. Users disliked artefacts from strong resynthesis. — [Paper PDF](http://vis.berkeley.edu/papers/narrationcoach/narrationcoach.pdf)
  - Difference: speech with a known script; no tune.

**D. Query by humming, comping and other tools**
- **US 6,476,306 B2, "Method and a system for recognizing a melody"**, Huopaniemi, Sorsa, Boda; Nokia, priority 2000. The system "possibly requests to repeat the audio sample: 'Listen again, re-input...'". The quoted passage does not name a part to repeat, so I read it as the whole sample. [PAGE] — [Google Patents](https://patents.google.com/patent/US6476306B2/en)
- **Apple Voice Memos**: the user moves to a point and uses Replace to record over that part. The user finds the part; no check of the tune is described. [SEARCH, official page] — [Apple Support](https://support.apple.com/guide/iphone/edit-or-delete-a-recording-iphc9bdaee83/ios)
- **OHMPACKS "Best Takes"** (open source, no paper): joins the best phrase from several takes, choosing the one in tune with the song's scale. The page describes no request to sing again. [PAGE] — [GitHub](https://github.com/singpentinkhappy/ohmpacks)
- **Wondera vocal comp tool**: marketing page says it ranks takes by pitch, timing and delivery and joins the best parts. [SEARCH] — [Wondera](https://www.wondera.ai/tools/en/AI-vocal-comp-takes-tools)

### Inferences
- Step by step, compared with the idea:

| Step | Already shown by | What I did not find |
|---|---|---|
| Find weak parts of a sung take | Huawei 2013, Yamaha 2002 (both against a reference) | Finding parts with NO TUNE, with no reference song |
| Ask for only that part | Amazon 2018 (speech, prompt), Huawei 2013 (system goes back to the weak line by itself) | Asking for a HUM of only that part |
| Take pitch from a hum, keep the voice of the first take | AIST 2012/2013 | The same with no lyrics file, no backing track and no manual selection |
| Align the hum to the gap | AIST (phoneme timing against known lyrics, fixed by hand) | Automatic alignment when user has no backing track and may change key or speed |
| Accept or ask again | Amazon 2018 (volume and tone match) | A tune-clarity check on the returned hum |

- An honest reviewer could call the idea a combination of VocaRefiner and score-marked re-singing. A stronger claim would need a new method (reference-free "no tune here" detection, or key and time matching of a hum to a speech-like gap) or a new finding from users. A claim resting only on the flow is weak.
- VocaRefiner is the paper that must be cited first and compared with directly.

### Gaps
- I did not find a system that does the full chain for a new, unknown tune. This is not proof that none exists.
- Search phrases used (web search, 27 December 2026):
  - "detect low-confidence segments singing recording prompt user to re-sing or hum only that part melody transcription"
  - "patent karaoke re-record only section of vocal poor pitch score prompt user re-sing segment splice"
  - "query by humming patent prompt user to hum again portion unclear low confidence"
  - "patent karaoke mark low scoring phrases user re-sings phrase replace recorded phrase"
  - "automatic vocal comping multiple takes select best segments pitch accuracy"
  - "voice recording app automatically detects unclear or noisy section asks user to re-record that part and merges patent"
  - "singing voice dataset collection interface detects mispitched phrase asks singer to re-record phrase"
  - "humming guided singing pitch correction amateur ... repair off-key recording"
  - "patent music composition humming input re-input ... 鼻歌 再入力 区間 作曲"
  - Japanese: "カラオケ 歌唱 採点 低い 区間 再録音 差し替え 特許 フレーズ 歌い直し 自動 抽出"
  - Chinese: "哼唱 旋律 识别 重新录制 片段 音准 不准 提示用户 重唱 专利 拼接"; "K歌 演唱 录音 逐句 评分 低于阈值 重录 该句 替换 原录音 专利 片段重录"; "专利 歌曲创作 哼唱 清唱 旋律提取 置信度 低 片段 提示 重新哼唱 替换 音符"
- Not searched directly: J-PlatPat, CNIPA, Espacenet, ACM DL and IEEE Xplore search pages. No patent class search. No legal check of patent status.
- BandLab, Logic Pro and songwriting apps were not checked in their own manuals. Punch-in recording is ordinary practice, but I have no source here for each app.

## Which work recovers the INTENDED melody from poor singers?

### Takeaway
There is a clear line of work, from error models (2004) to singer training (2010) to music language models (2025-2026). Those I opened work on the pitch the singer did produce. None that I opened says it handles parts that are plain speech, and none asks the singer for more input on one part.

### Cited Findings
- **"A Comprehensive Trainable Error Model for Sung Music Queries"**, Colin J. Meek and William P. Birmingham, Journal of Artificial Intelligence Research 22 (2004), 57-91. [FULL for abstract and introduction] A hidden Markov model of singer errors: local and cumulative errors, transposition, tempo change, insertions, deletions, modulation. — [arXiv copy](https://arxiv.org/pdf/1107.0054)
  - Difference: it compares a query with songs in a database, so the target must exist. An ISMIR 2002 version is titled "Johnny Can't Sing" [SEARCH] — [ISMIR archive](https://archives.ismir.net/ismir2002/paper/000016.pdf)
- **"User-Specific Learning for Recognizing a Singer's Intended Pitch"**, Andrew Guillory, Sumit Basu, Dan Morris, AAAI 2010, pp. 960-966. [PAGE: abstract page opened; PDF could not be downloaded] A short training session per singer cuts pitch classification errors by 20 to 30 percent for an average user against a baseline like commercial tools. — [Microsoft Research](https://www.microsoft.com/en-us/research/publication/user-specific-learning-recognizing-singers-intended-pitch/); authors and pages from [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/7645) [SEARCH]
  - Difference: extra input is a general training session before use, not a request about one unclear part.
- **"BERT-APC: A Reference-free Framework for Automatic Pitch Correction via Musical Context Inference"**, Sungjae Kim, Kihyun Na, Jinyoung Choi, Injung Kim, arXiv 2511.20006 (v3, April 2026). [FULL for abstract] Uses a music language model to infer the intended notes from detuned singing with no reference. Beats ROSVOT by 10.49 percentage points in raw pitch accuracy on highly detuned samples. — [arXiv](https://arxiv.org/pdf/2511.20006)
  - Difference: guesses from context with no question to the user. This is the natural "no extra input" baseline.
- **"MIDIBack: Harmony-Aware Singing Pitch Correction via Joint Vocal-Accompaniment Symbolic Modeling"**, Joaquim Cavalcante, Yicheng Gu, Adriel Trajano, Yuri de Malheiros, Thais Gaudencio, arXiv 2609.28008 (September 2026). [FULL for abstract] 78.6% overall raw pitch accuracy under artificial note corruption. Without the accompaniment, accuracy fell from 81.5% to 35.8% under global shift. — [arXiv](https://arxiv.org/pdf/2609.28008)
  - Difference: needs the accompaniment; no user query.
- **"Improving Singing-to-MIDI Transcription through Personalized Neural Network Models"**, Utrecht University thesis. [SEARCH] — [Thesis PDF](https://studenttheses.uu.nl/server/api/core/bitstreams/03a51adb-c647-4e9c-8b07-eaa5652844fe/content)

### Inferences
- MIDIBack's drop without accompaniment suggests that voice alone often does not hold enough information. That supports asking the user when the tune is missing, but it does not prove it for this case.
- A fair test needs three rivals: no question (BERT-APC style guess), hum the WHOLE tune again, and hum only the unclear parts. The whole re-hum is the hard rival, because a short tune is quick to hum in full.

### Gaps
- No opened paper tests singing that turns into speech inside one take. Search used: "out-of-tune singing intended melody transcription amateur singers neural robust note estimation" and "query by singing/humming combining melody and lyrics singing humming discrimination speech-like query". The second search returned only general query-by-humming material.

## Which work combines a spoken or lyrics take with a separate hum or melody?

### Takeaway
Combining spoken words with a separate melody, including a hum, is well known in both research and products. The works I opened apply one melody source to a phrase or song, not only to the unclear parts of a take.

### Cited Findings
- **"Speech-to-Singing Conversion in an Encoder-Decoder Framework"**, Jayneel Parekh, Preeti Rao, Yi-Hsuan Yang, arXiv 2002.06595 (ICASSP 2020). [FULL for method section] Input is speech plus a melody contour taken "from a different source such as humming or reference singing". Speech is stretched to the melody length by one factor. — [arXiv](https://arxiv.org/pdf/2002.06595)
  - Difference: the whole input is speech and gets one full melody. No search for unclear parts.
- **"Vevo2: A Unified and Controllable Framework for Speech and Singing Voice Generation"**, Xueyao Zhang, Junan Zhang, Yuancheng Wang, Chaoren Wang, Yuanzhe Chen, Dongya Jia, Zhuo Chen, Zhizheng Wu, arXiv 2508.16332 (v2, December 2025); the project's GitHub citation gives IEEE/ACM TASLP 2026 [SEARCH]. [PAGE] Humming-to-singing: text, a hum and a singer reference go in; singing comes out. — [arXiv](https://arxiv.org/html/2508.16332v2)
  - Difference: makes a new voice recording from typed text and a full hum. The part read did not discuss partial or unclear input.
- **"YingMusic-Singer: Zero-shot Singing Voice Synthesis and Editing with Annotation-free Melody Guidance"**, Junjie Zheng and others, arXiv 2512.04779 (December 2025). [FULL for abstract] Any lyrics follow any reference melody audio without phoneme alignment. — [arXiv](https://arxiv.org/pdf/2512.04779)
- **"MeloDISinger: Melody-Aware & Duration-Preserving Singing Voice Editing with Audio Infilling"**, Yoonjeong Park, Jaekwon Im, Juhan Nam, arXiv 2606.30580 (June 2026). [FULL for abstract] Fills an edited region of a sung recording while keeping the audio around it. The edit is new WORDS; the melody is kept. A text search of the paper found no mention of humming. — [arXiv](https://arxiv.org/pdf/2606.30580)
  - Relevant to the joining step only.
- **"Separation by Humming: User-Guided Sound Extraction from Monophonic Mixtures"**, Paris Smaragdis and Gautham J. Mysore, WASPAA 2009: the user sings or hums a part to show which sound to extract. A 2025 follow-up is GuideSep (arXiv 2507.01339). [SEARCH] — [Adobe Research](https://research.adobe.com/publication/separation-by-humming-user-guided-sound-extraction-from-monophonic-mixtures), [GuideSep](https://arxiv.org/pdf/2507.01339)
  - A hum as a guide to a machine, but for separating a mix, not for a poor vocal.
- **Speech-to-song patents**, "Automatic conversion of speech into song, rap or other audible expression having target meter or rhythm" (US 9,324,330 B2 and family), Smule. The text names the **Songify** app as an example. It cuts speech into segments and fits them to the rhythm of a target song. The tune comes from the target song, not from the user. [FULL for the start of claim 1 and the Songify passages] — [Google Patents](https://patents.google.com/patent/US9324330B2/en)
- Products:
  - Google Hum to Search matches a hum to known recordings by embeddings, with no written melody in between. It finds existing songs; it does not repair a recording. [SEARCH] — [Google Research blog](https://research.google/blog/the-machine-learning-behind-hum-to-search/)
  - Vochlea Dubler 2 turns singing or humming into MIDI in real time. [SEARCH] — [Vochlea](https://vochlea.com/products/dubler2)
  - Suno's editor has "Replace Section", where the user selects a region to regenerate. This generates new audio; the user chooses the region. [SEARCH] — [Suno help](https://help.suno.com/en/articles/6141505)
  - Third-party guides describe humming into Suno and using Cover. Not official. [SEARCH] — [Undetectr guide](https://undetectr.com/blog/suno-v6-voice-memo-to-song)

### Inferences
- "Speech plus hum gives singing" cannot be claimed as new. The open point is a mixed recording: keep the parts that have a tune, and use a hum only where the tune is missing.

### Gaps
- Udio, ByteDance and Yamaha product features were not confirmed from their own pages. Yamaha appears here only through the karaoke patent and VocaListener ([AIST page](https://staff.aist.go.jp/t.nakano/VocaListener), [SEARCH]).
- Searches used: "speech-to-singing conversion humming melody guidance spoken lyrics separate hum recording"; "2025 2026 arXiv singing voice editing partial re-recording inpainting hum melody condition"; "Suno Udio upload humming replace section".

## Interactive correction with speech recognition: closest analogue and what it showed

### Takeaway
Repeating only the wrong words is the closest analogue, and it is a warning. Saying the wrong part again in the same way worked badly (35% correct), while switching to a different kind of input worked much better (75 to 87%). Automatic marking of errors at 89% accuracy did not save time.

### Cited Findings
- **"Multimodal Error Correction for Speech User Interfaces"**, Bernhard Suhm, Brad Myers, Alex Waibel, ACM Transactions on Computer-Human Interaction 8(1), March 2001. [FULL for the study section] 15 participants, within-subject. — [PDF](https://isl.iar.kit.edu/downloads/publication_multimodal_error_correction.pdf)
  - Correction accuracy: respeaking 35%, handwriting 75%, spelling 82%, typing 87%, choosing from a list 24%. — [same](https://isl.iar.kit.edu/downloads/publication_multimodal_error_correction.pdf)
  - Correct words fixed per minute: respeak 2.7; speech and pen 4.8; speech and pen with the system marking likely errors 4.1; keyboard and mouse 6.6. — [same](https://isl.iar.kit.edu/downloads/publication_multimodal_error_correction.pdf)
  - The 4.8 against 4.1 difference was NOT statistically significant. The authors still conclude that at 89% tagging accuracy, automatic marking did not help, and that perfect marking would. — [same](https://isl.iar.kit.edu/downloads/publication_multimodal_error_correction.pdf)
  - Users first prefer to speak again, then learn to avoid it because it fails. — [same](https://isl.iar.kit.edu/downloads/publication_multimodal_error_correction.pdf)
- **"Interactive Recovery from Speech Recognition Errors in Speech User Interfaces"**, Suhm, Myers, Waibel, ICSLP 1996; and a related short paper by Suhm and Waibel on using repair context. [FULL for the context paper's results; its exact title was not visible in the copy opened] Using the words before the error raised respeaking accuracy from 35.7% to 54.8% (42 repairs only). — [KIT copy](https://publikationen.bibliothek.kit.edu/308097/2423)
- **"Speech and Speech Recognition during Dictation Corrections"**, Keith Vertanen, Interspeech 2006. [FULL for abstract and conclusion] People change how they speak when correcting: slower, more pauses, wider pitch range. Short isolated corrections caused serious problems for one recogniser (HTK) and only a small loss for another (Dragon). — [PDF](https://www.keithv.com/pub/speechduring/speech_rec_dictation_corrections.pdf)
- **US 7,983,912 B2, "Apparatus, method, and computer program product for correcting a misrecognized utterance using a whole or a partial re-utterance"**, Hideki Hirakawa and Tetsuro Chino, Toshiba, priority 2005. [FULL for part of claim 1] The system finds which part of the first utterance matches the new one, then corrects only that part. — [Google Patents](https://patents.google.com/patent/US7983912B2/en)
  - Difference: the user decides what to repeat, and matching relies on the two recordings sounding alike. A hum and a spoken phrase do NOT sound alike, so this alignment method would not transfer directly.
- **Targeted clarification questions** in spoken dialogue: ask about the part not understood instead of "please repeat". US 9,953,644 B2 and work by Svetlana Stoyanchev and others. [SEARCH] — [US 9953644](https://patents.google.com/patent/US9953644B2/en), [AISB paper](http://doc.gold.ac.uk/aisb50/AISB50-S21/AISB50-S21-Stoyanchev-paper.pdf)

### Inferences
- Humming is a change of input type, because it removes the words. The speech results therefore give a reason to ask for a hum and not "sing it again". This is an analogy only; it has not been shown for tunes.
- The marking must be reliable. Too many wrong requests could cost more time than humming everything again. Measure false requests, not only missed gaps.
- Use the clear notes before and after the gap to help read the hum, as the repair-context result suggests.
- Hypotheses to test: the returned hum may be slower (Vertanen saw this for speech corrections) and may be in a different key (no source found). If so, a plain cut and paste would fail.

### Gaps
- No opened study measures user effort for partial re-singing or re-humming against a full second take. This looks like a useful open question to test with people.

## Active learning or uncertainty-driven queries to the user for music transcription

### Takeaway
Uncertainty-driven questions exist for melody extraction, but the person asked is an annotator who labels pitch, and the goal is to adapt a model. I did not find work that asks the original singer to supply missing melody by voice.

### Cited Findings
- **"Interactive singing melody extraction based on active adaptation"**, Kavya Ranjan Saxena and Vipul Arora, arXiv 2402.07599 (2024); a search result lists it in IEEE/ACM TASLP 2024. [FULL for abstract and introduction] The model picks the time frames where it is least confident, a human annotates the pitch there, and the model adapts by meta-learning. — [arXiv](https://arxiv.org/pdf/2402.07599)
  - Difference: finished songs with mixed instruments, where the tune IS there but the model is unsure. In the idea, the tune is NOT there. The answer is a pitch label, not a hum.
- **"Improving Active Learning for Melody Estimation by Disentangling Uncertainties"**, Aayush Jaiswal, Parampreet Singh, Vipul Arora, arXiv 2509.17375 (September 2025). [FULL for abstract and introduction] Separates uncertainty from unclear data (aleatoric) and from model ignorance (epistemic). Epistemic is better for choosing what to label. — [arXiv](https://arxiv.org/pdf/2509.17375)
- **"Uncertainty Quantification in Melody Estimation using Histogram Representation"**, arXiv 2505.05156. [SEARCH] — [arXiv](https://arxiv.org/pdf/2505.05156)
- **"Interactive Deep Singing-Voice Separation Based on Human-in-the-Loop Adaptation"**, Tomoyasu Nakano, Masahiro Hamasaki, Masataka Goto and co-authors, ACM IUI 2020. [FULL for relevant passages] The user fixes PART of the F0 curve with the mouse and the model uses it to improve the rest. Tested by simulation and a pilot with one expert musician. — [PDF](https://staff.aist.go.jp/m.goto/PAPER/IUI2020nakano.pdf)
  - Difference: the user finds the errors and draws the pitch; needs musical skill.
- **Songle** (ISMIR 2011) lets web users correct melody errors, and **"Human-in-the-Loop Adaptation for Interactive Musical Beat Tracking"** (ISMIR 2021) fixes remaining beat errors after a few user corrections. [SEARCH] — [Songle](https://ismir2011.ismir.net/papers/OS4-1.pdf), [Beat tracking](https://www.yamo-n.org/hilbeats/ISMIR2021.pdf)

### Inferences
- The two kinds of uncertainty give a useful way to state the problem. A speech-like part is mainly unclear DATA, so more training may not recover the tune and only new input from the singer can. Active-learning work prefers the other kind. This framing is mine, not a published result, and needs a test.
- Safe wording for a paper: "Prior systems let users replace the pitch of a sung passage with a hummed one [VocaRefiner], and mark low-scoring lines against a reference [CN103165119B]. In our search we did not find a system that locates passages without a clear tune when no reference is available, and requests a hum for only those passages."
- Unsafe wording: "first to combine humming with a sung recording", "first to ask for partial re-recording", "nobody has done this".

### Gaps
- Search used: "uncertainty active learning user query music transcription interactive user-assisted singing melody extraction annotate few segments"; "interactive music transcription vocal imitation user sings or hums to correct transcription"; "ISMIR interactive singing transcription user correction re-estimate F0". 
- Papers that cite VocaRefiner: OpenAlex text search returned one work, "Unisoner" (2014, chorus creation from web singing). Semantic Scholar lists 8 citations, but the list could not be loaded (HTTP 429). A web search ("papers citing VocaRefiner interactive singing recording system amateur singers retake suggestion recording support") gave Goto's ICSP 2014 overview and a 2019 review by Humphrey and others. The 8 citing papers are still unread and should be read before any "first to" claim.
