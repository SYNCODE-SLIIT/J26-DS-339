# Recording help and choices: checks, repair, one small request, and what to do when the user says no

Scope: a web page where a person without musical knowledge sings, hums or reads for up to 20 seconds. The next program always receives a repaired file, never the raw one. Checked 28 December 2026.

How to read this: "Cited Findings" come from the linked source. "Inferences" are design advice drawn from them and are not proven for this app. "UNVERIFIED" means seen only in a search summary; the page itself was not opened.

## Which quality checks are used at or right after recording, with what limits, and which no-reference measures work on singing or humming?

### Takeaway
Real systems use a few simple checks (level, noise, "was a voice found?", length) and ask for a retry at once. Published limits differ greatly and come from speech, so they should be starting values only. For singing and humming, the most useful check is "can the notes be read?"; for reading aloud it is "was speech found?". This is because the open no-reference quality scores are weak on singing, and nothing was found that tests them on humming.

### Cited Findings

**Speech collection**
- A browser-based speech recorder checks two things before sending: level and noise. Its example range for the largest sample is 20,000 to 30,000 on a 16-bit scale. Signal-to-noise is estimated by comparing the average power at the start of the recording with the average power of the whole. If a check fails, the speaker is told to try again. No rejection rates are reported. — [Multi-platform recording system, 2019](https://arxiv.org/pdf/1912.09148)
- A 3,000-hour phone-collected speech set accepted a clip only with a signal-to-noise ratio of at least 40 dB and a 48 kHz check. Speakers could listen and re-record before sending. — [AfriVoices-KE](https://arxiv.org/pdf/2604.08448)
- By contrast, a Persian read-speech set used personal devices with no signal-to-noise limit (UNVERIFIED, search summary). — [Neyshekar](https://arxiv.org/pdf/2609.14542)
- One text-to-speech collection flags a take as clipped when any sample is above 0.99 of full scale (UNVERIFIED, search summary). — [BanglaBox](https://arxiv.org/pdf/2610.09211)
- Common Voice tells its human checkers to reject for volume only in extreme cases: so loud that it breaks up, or so quiet that it cannot be understood. Some noise is allowed if all the words can be heard (UNVERIFIED, search summary). — [Common Voice guidelines text](https://pontoon.mozilla.org/gsw/common-voice/web/locales/common-voice/en/pages/guidelines.ftl)

**Online singing studies (closest to this app)**
- A study with 1,797 online participants had people talk or sing into a sound meter first, then played their own recording back and asked if they could hear themselves. — [Large online singing study, 2023](https://research.gold.ac.uk/36541/1/Anglada-Tort_2023.pdf)
- Its later check was about usable content, not sound quality: a trial failed if the number of notes found was wrong. After each practice trial people were told how many notes were found, and were reminded of the instructions if some were missing. — [same study](https://research.gold.ac.uk/36541/1/Anglada-Tort_2023.pdf)
- Its cleaning limits: remove the first 100 ms (loud artefacts at the start), ignore pieces shorter than 35 ms, drop a piece if more than 20% of it is over 6 semitones from its median, and keep only 65 to 622 Hz. — [same study](https://research.gold.ac.uk/36541/1/Anglada-Tort_2023.pdf)
- A public online singing test first tests speaker and microphone. It then asks the person to record again only when the sound is not good enough to extract a sung pitch. — [Online singing accuracy test, chapter](https://ubwp.buffalo.edu/apal-pfordresher/wp-content/uploads/sites/79/2022/01/PfordresherDemorest_2020_AIRS_chapter.pdf)
- That test's automatic scoring completed on 99% of 1,216 lab recordings and 88% of 1,082 noisy classroom recordings of young children. The main reasons for failure were missing notes or no pitch found. — [same chapter](https://ubwp.buffalo.edu/apal-pfordresher/wp-content/uploads/sites/79/2022/01/PfordresherDemorest_2020_AIRS_chapter.pdf)
- Online and lab recordings gave the same pitch accuracy although the harmonic-to-noise ratio differed (it was higher online). In a second experiment, added white noise of about 70 dB did change pitch accuracy; software and microphone type did not. — [Remote and lab voice comparison, 2023](https://ubwp.buffalo.edu/apal-pfordresher/wp-content/uploads/sites/79/2023/06/HondaPfordresher_inpress_ACP.pdf)

**Humming search**
- Guides for Google's hum search tell people to hum for 10 to 15 seconds and then show a list of possible matches, not one answer (UNVERIFIED, search summary). — [IEEE Spectrum](https://spectrum.ieee.org/google-hum), [How-To Geek](https://www.howtogeek.com/696191/how-to-hum-to-search-for-a-song-using-google/)

**Browser settings**
- The W3C standard says automatic gain and noise suppression are often wanted, but there are cases where it is better to turn them off "so that the audio is not altered". Pages can control this. — [W3C Media Capture and Streams](https://www.w3.org/TR/mediacapture-streams/)
- A browser may be unable to turn them off. In that case it reports only `true` as a possible value, so the page can detect it. — [W3C Media Capture and Streams](https://www.w3.org/TR/mediacapture-streams/)

**No-reference quality scores**
- Speech quality models "perform poorly on the singing task". Per-clip rank correlation with human scores, averaged over three test sets: DNSMOS 0.33, UTMOS 0.36, SingMOS 0.53. SingMOS falls to 0.09 on its least familiar test set. — [SingMOS-Pro, Table 3](https://arxiv.org/pdf/2510.01812)
- For singing pulled out of mixed music, five no-reference scores (PAM, SingMOS, XLS-R-SQA and two Audiobox Aesthetics scores) were tested. None went above a correlation of 0.51 for both types of system tested. — [Singing separation metrics study, 2025](https://arxiv.org/pdf/2507.11427)
- Audiobox Aesthetics is an open model for speech, music and other sound. The model card gives the licence as CC-BY 4.0 (UNVERIFIED, search summary; read the licence file before use). — [Model card](https://huggingface.co/facebook/audiobox-aesthetics)

### Inferences
- **Check in this order:** (1) was any voice found, (2) is there enough of it, (3) is it clipped, (4) is it too quiet, (5) is it too noisy, (6) can the next steps use it after repair.
- **Only three results lead to a request:** no voice found, too little voice, or the REPAIRED sound still cannot be used (check 6). Clipping, low level and noise only choose the repair and explain the cause. Show one message at a time.
- **Check 6 depends on what the person did.** For singing and humming: can enough notes be read? Reading aloud is allowed and has few steady notes, so it must not fail for that reason. Steady pitch may only help choose between sung and spoken handling; it must never cause a request by itself.
- **Do not copy 40 dB.** Some clean home recordings would probably fail it. Set limits on own development recordings by finding where notes, key and beat start to get worse.
- **Starting values to test (proposals, not published for humming):**

| Check | Starting value | First action |
|---|---|---|
| Clipping | several samples in a row at or above 0.99 of full scale | repair; ask only if check 6 still fails after repair |
| Level | largest sample far below the 20,000 of 32,768 example (about -4 dBFS) | raise the level, never ask for level alone |
| Noise | compare voice parts with quiet parts, not only the start | reduce noise; ask only if check 6 still fails after repair |
| Voice | share of time with any voice, spoken or sung (speech detector or voiced sound) | ask again if almost none |
| Length | proposal: under about 3 seconds of voice | ask for a little more |

- A whole recording with one fixed level target would reject people who just sing softly. Low level is fixable when noise is low, so repair it silently in the flow and list it in "what we changed".
- The start-of-recording noise estimate fails if the person starts at once. Use the quietest parts of the whole recording as well.
- Ask the browser to turn automatic gain, noise suppression and echo cancelling off, then read back what was really set and store it. Whether "off" helps the notes on phones needs a test; it was not found in a source.
- A short live level bar with "We can hear you" before recording is cheap and used in the singing study.
- Do not use DNSMOS, UTMOS, SingMOS or Audiobox as the pass rule. At most, log them.

### Gaps
- No published test was found for when a READING is good enough to be turned into a tune. This needs its own rule and its own check on development recordings.
- No published limits for humming were found for level, noise, clipping, echo or length.
- No study was found that tests any open no-reference score on humming, or on home recordings of untrained singers.
- No published echo (reverberation) limit used as a gate in a consumer recorder was found.
- Commercial karaoke apps and voice assistants do not appear to publish their capture limits; nothing reliable was found.

## What is known about asking people to repeat only a part, how many re-asks they accept, and how to word it?

### Takeaway
Stopping after two or three requests is common voice-assistant guidance, not a result from singing research. Two is the careful choice. Repeated asking raises frustration, and changing the wording helps more than repeating the same words. Repeating only a part is normal practice in studios, but no study with untrained singers was found.

### Cited Findings

**How many times**
- Google's conversation guidance: stop after 2 failed re-asks "to avoid further user frustration", and never more than 3 errors in a row. — [Google conversation design, errors](https://developers.google.com/assistant/conversation-design/errors.md)
- This Google page was written for its Assistant developer platform, which may no longer be active (UNVERIFIED); treat it as older design advice.
- The first re-ask should be short and not dwell on the error. The second should add help, such as an example, and should not repeat the same words. If the information is not needed, move on. — [same guidance](https://developers.google.com/assistant/conversation-design/errors.md)
- Dialogflow CX recommends at most 3, then a hand-over to a person (UNVERIFIED, search summary). — [Voice agent design](https://docs.cloud.google.com/dialogflow/cx/docs/concept/voice-agent-design)
- The online singing study allowed at most four failed trials per chain in each round, "to avoid fatigue". Participants were recruited through a paid online work site, so real users may accept fewer. — [Large online singing study, 2023](https://research.gold.ac.uk/36541/1/Anglada-Tort_2023.pdf)

**What repeated asking does**
- In a set of 664 phone dialogs with 9 systems, people who repeated the same words were frustrated more often than people who rephrased (34% against 24%), and over-pronounced more often (68% against 50%). Only part of the set was labelled: 392 dialogs for emotion and 149 for over-pronouncing. — [Wording in error-correction dialogs, 2003](https://cs.columbia.edu/~julia/papers/goldberg03.pdf)
- Most systems understood frustrated users worse. The authors conclude that apologies and rephrasing by the system are useful. — [same study](https://cs.columbia.edu/~julia/papers/goldberg03.pdf)

**Repeating a part**
- Correcting a voice request by repeating only the misheard words can work: one system reports 19% relative fewer word errors at a 2% false alarm rate (UNVERIFIED, search summary; speech, not singing). — [Repetition-based recovery, 2021](https://arxiv.org/abs/2108.01208v1)
- Studio advice is to start the new part in a gap where the singer is silent, so that the join is not heard (UNVERIFIED, search summary). — [Punch-in primer](https://www.bmi.com/news/entry/punch-in-primer)
- Joins are easiest to hide in silence and noisy sounds, and hardest inside held vowels (UNVERIFIED, search summary). — [Sound on Sound](https://www.soundonsound.com/techniques/vocal-comping-editing)
- Studio advice also warns that repeating the same part many times can hurt a singer's confidence (UNVERIFIED, search summary). — [Splice](https://splice.com/blog/vocal-comping-tips/)

**Wording**
- Use plain words and a kind tone, avoid "invalid" and "incorrect", do not shift blame to the user, keep what they already gave, and offer a small list of possible fixes. — [Nielsen Norman Group](https://www.nngroup.com/articles/error-message-guidelines/)
- Say what went wrong and how to fix it. — [GOV.UK Design System](https://design-system.service.gov.uk/patterns/validation) (UNVERIFIED, search summary)
- Sources disagree on "sorry". The 2003 dialog study found apologies useful; GOV.UK-based advice says to leave out "please" and "sorry" in form errors (UNVERIFIED, search summary). — [Study](https://cs.columbia.edu/~julia/papers/goldberg03.pdf), [UK Department for Education design history](https://design-histories.education.gov.uk/record-concerns-and-support-for-trusts/making-error-messages-more-consistent)

### Inferences
- **Repair first, ask second, ask at most twice.** After that, continue with the best repaired version and say so.
- **How the part request could work:** play the 2 to 3 seconds before the weak part, show a countdown, record from one silent gap to the next, then stop automatically. Join only inside silence.
- **Why the lead-in matters:** an untrained singer may start the new part higher or lower than before. Shift the new part to fit the old one if the difference is steady. If it does not fit, keep the old repaired part. This is a proposal and needs its own test.
- **If there is no silent gap, or more than about half is weak, ask for the whole recording again.** The "half" is a proposal.
- **Always keep the first take.** A new part replaces the old one only if check 6 gets better afterwards.
- **Make the second request different from the first.** Add a concrete example or a new action, not the same line.
- Suggested wording (not tested with users):

| Situation | First request | Second request |
|---|---|---|
| Weak part | "One small part was hard to hear. Can you do just that part again?" | "Try that part once more, a little closer to the phone." |
| Too noisy | "There was a lot of noise around you. Can you move somewhere quieter and try again?" | "Hold the phone about a hand away from your mouth, and try once more." |
| Too short | "Nice start. Can you add a little more?" | "Carry on from here. We will play the last bit first." |
| Nothing heard | "We could not hear a voice. Check that your microphone is on, then try again." | "Say 'hello' first. The bar should move." |
| After two tries | "Thanks. We will work with what we have." | none |

- Every request needs a visible "Skip, use what you have" button.

### Gaps
- No study was found on how many re-recordings hobby singers or hummers accept. The limit of two comes from voice dialogs.
- No study was found that compares a part re-recording with a full re-recording for people without training.
- No app documentation with useful detail on part re-recording was found for karaoke apps.

## When a user rejects an automatic result, which designs work?

### Takeaway
The best supported pattern is small, simple control: a few alternatives, a way to compare with the original, and a way to fix one part. In a study of 21 music beginners this raised trust and ownership. Asking for a reason is supported only as a general guideline, so the reason must change the result directly.

### Cited Findings

**General guidelines**
- Microsoft's 18 guidelines include: make it easy to dismiss (G8); make it easy to edit, refine or recover (G9); when unsure, ask or do less (G10); explain why (G11); allow feedback on details (G15); show at once what the user's action changes (G16). — [HAX Design Library](https://www.microsoft.com/en-us/haxtoolkit/library/)
- They were tested by 49 design practitioners on 20 products (UNVERIFIED, search summary). — [Microsoft Research](https://www.microsoft.com/research/publication/guidelines-for-human-ai-interaction/)

**Even a little control helps**
- In forecasting tasks, people used an imperfect algorithm far more when they could change its answer slightly: 73% to 76% against 32% in the first study. — [Overcoming algorithm aversion, 2018](https://marketing.wharton.upenn.edu/wp-content/uploads/2020/07/Dietvorst-Overcoming-Algorithm-Aversion.pdf)
- The amount of control hardly mattered: 71%, 71% and 68% for large, medium and very small changes. This was about number forecasts, not music. — [same paper, Study 3](https://marketing.wharton.upenn.edu/wp-content/uploads/2020/07/Dietvorst-Overcoming-Algorithm-Aversion.pdf)

**Music tools for beginners**
- A 21-beginner study compared a music tool with simple controls against one without. With controls, users felt more ownership (5.2 against 3.8 out of 7), more control (5.9 against 3.5) and more trust in its ability (6.1 against 4.8). Reported effort was not significantly different. — [AI steering tools, CHI 2020](https://youralien.github.io/files/cococo_chi2020_copy.pdf)
- That tool showed three alternatives by default, in context, always beside the "original", and users could refuse all of them. — [same paper](https://youralien.github.io/files/cococo_chi2020_copy.pdf)
- Users could notice that something was wrong but not say which note. They wanted to work part by part and disliked "rolling dice". — [same paper](https://youralien.github.io/files/cococo_chi2020_copy.pdf)
- When results were poor, some beginners blamed their own input: "it's probably me because of what I generated". — [same paper](https://youralien.github.io/files/cococo_chi2020_copy.pdf)
- A sing-to-song tool gave 13 people without music theory only a few controls: record, play, tempo, a "happy" slider and a "jazz" slider. Three musicians agreed that 73% of the results were appropriate, against 23% with a tool where users picked the chords themselves. — [MySong, CHI 2008](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/mysongchi2008.pdf)
- In that tool users could re-record as often as they wanted within ten minutes, and could "carry a tune", so it did not cover very weak singers. — [same paper](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/mysongchi2008.pdf)

### Inferences
- **The rule "never the raw file" conflicts with free dismissal (G8).** A fair solution: the user can reject any version, but every choice offered for the next step is a repaired version. The raw file can be played for comparison and is never offered as "use this".
- **Separate two kinds of complaint.** A complaint about SOUND changes only the listening copy. A complaint about CONTENT (the wrong ups and downs, a wrong part) changes both files. In this way a dislike of the voice sound does not push the hand-over file back towards the raw recording.
- **Recommended flow when the user says "Not right":**
  1. One question: "What is wrong?" with the buttons below, plus "Not sure".
  2. Each answer starts one fixed action, so the question is never asked for nothing:

| Button | Kind | What the user hears next | What the next program gets |
|---|---|---|---|
| "It does not sound like me" | sound | a lighter change to the voice sound | the same repaired file as before |
| "It sounds noisy or strange" | sound | different noise cleaning | the same repaired file as before, unless the new cleaning measures better |
| "It goes up or down in the wrong places" | content | two other readings of the unsure places | the chosen repaired version |
| "One part is wrong" | content | user taps the part, then hears another version or does it again | repaired file with that part replaced |
| "Not sure" | either | two other repaired versions, with neutral names | the chosen repaired version |

  3. After two rounds, stop asking. Offer "Use the one I liked most" or "Start again".
- **Floor for every hand-over file:** it is repaired, and in the app's own checks it is no harder for the later steps to use than the current one. Versions below the floor are not offered for the next step.
- **"Does not sound like me" is weak proof of a bad repair.** In one study, most people who were told a recording might be changed thought their own unchanged voice was changed (see the next question). Let them play their own recording first, then judge.
- **Tell the user which kind of change they made.** If only the listening copy changed, say so (see the next question). Otherwise the choice looks bigger than it is.
- **OWNER DECISION: what if the user's chosen content is harder for the later steps to use?** Option A: respect the choice and send it, still repaired. Option B: keep the better file and tell the user openly. The floor above follows option B, which fits the owner's rule that the next step always gets the good file. No source settles this.
- **OWNER DECISION: when no voice exists at all, there is nothing to repair.** Advice: send nothing and ask again, instead of inventing a tune. This would be the one exception to "always".
- Offer at most three versions, with neutral names ("Version 1", "Version 2").
- Say "We may have heard this wrong", never "You sang this wrong", since beginners already blame themselves.
- Keep an undo that returns to the previous repaired version.

### Gaps
- No study was found where users reject a repaired version of their own voice and are then helped. This exact case looks untested in what was found.
- No direct comparison was found between "ask one reason", "show alternatives" and "let them fix a part".
- No reliable source was found on how current commercial humming-to-song tools handle rejection.

## How should a system tell the user honestly that it changed their input?

### Takeaway
Say it before the first listen, in one plain sentence, name the changes, and let people hear their own recording beside the result. Guidelines support explaining and showing effects, but no study was found that tests such a message for repaired singing.

### Cited Findings
- Make clear how often the system may be wrong (G2), why it did what it did (G11), and what the user's actions change (G16). — [HAX Design Library](https://www.microsoft.com/en-us/haxtoolkit/library/)
- Keeping the original beside the new versions lets users "always compare". — [AI steering tools, CHI 2020](https://youralien.github.io/files/cococo_chi2020_copy.pdf)
- In a small voice study, about 87% of the 46 people analysed thought an UNCHANGED recording of their own voice had been changed. They still knew it was their voice. They had been told it might be altered and had heard altered examples first, which probably raised this number. — [Own-voice pitch perception study](https://jcaa.caa-aca.ca/index.php/jcaa/article/download/4249/3706/7853)
- EU AI Act Article 50(2) asks providers to mark AI-made or AI-changed audio. It does not apply where the system performs "an assistive function for standard editing" or does "not substantially alter" the input. — [Article 50 text](https://artificialintelligenceact.eu/article/50/)
- Law firms report that Article 50 applies from 2 August 2026. Most give 2 December 2026 as the marking date for systems already on the market; one source gives 2 February 2027 (UNVERIFIED, search summary). — [Goodwin](https://www.goodwinlaw.com/en/insights/publications/2026/08/alerts-technology-dpc-eu-ai-act-transparency-obligations-now-in-force), [CMS](https://cms.law/en/nor/legal-updates/eu-ai-act-developments-key-political-agreement-on-the-digital-omnibus-on-ai-implementation-timeline-and-transparency-consultation)

### Inferences
- **Main line, shown before the play button:** "We cleaned your recording and fixed some small parts. This is still based on your voice."
- **Short list built from what really happened, not fixed text:** "Made it louder", "Removed background noise", "Fixed 4 small parts", "Filled in 1 short gap". Show only the true lines.
- **If nothing in the tune changed, say that:** "We only cleaned the sound."
- **If a user choice changed only the listening copy:** "This changes what you hear. The next step still uses our cleaned copy."
- **Two equal buttons:** "Your recording" and "Our version". Match their loudness, so that the louder one does not win unfairly.
- **Be open about the next step:** "The next step uses our version, not your first recording." This is the most important honest line, because it is the one users would not guess.
- **If the hand-over file differs from what they heard, add:** "The next step uses a simpler copy of what you just heard."
- **Say when unsure:** "We were not sure about this part", with a mark on it.
- **Do not claim "your voice" if the sound was made by a voice model.** Say "a computer voice based on yours".
- Moving notes and filling gaps may count as more than "standard editing". This is a question for a legal check if the app is offered to people in the EU; it is not answered here.

### Gaps
- No user study was found that compares ways of telling singers that their voice was corrected.
- No evidence was found on whether telling users lowers how much they like the result.
- The law of the country where the app will be used was not researched.

## How can preference be tested well with only 2 to 12 listeners?

### Takeaway
Use blind pairs in random order with matched loudness, write the rule down before the test, and report results per person. Two people can find clear faults but cannot show what people in general prefer. Twelve people can show only a very strong preference.

### Cited Findings
- The newest ITU general guide for sound tests (BS.1284-3, December 2026) says there should normally be at least 10 expert or 20 non-expert listeners. — [ITU-R BS.1284-3](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1284-3-202612-I!!PDF-E.pdf)
- For pairs without a reference: play 1, 2, 1, 2, with the order of the two chosen at random. — [same guide](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1284-3-202612-I!!PDF-E.pdf)
- Clips should be no longer than 15 to 20 seconds, a musical phrase should not be cut, and one session should last at most 15 to 20 minutes without a break. — [same guide](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1284-3-202612-I!!PDF-E.pdf)
- When people test alone, let them control the switching themselves. Practise first. — [same guide](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1284-3-202612-I!!PDF-E.pdf)
- For strictly controlled tests, 20 people are "often sufficient". — [ITU-R BS.1116-3](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1116-3-201502-I!!PDF-E.pdf)
- For comparison, the sing-to-song study used 13 users and 3 blind raters. — [MySong, CHI 2008](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/mysongchi2008.pdf)

### Inferences
- **Count people, not clicks.** Ten answers from one person are not ten independent answers. Give each listener one overall result (which version they chose more often), then count listeners. Leave out ties, and report how many there were.
- **How many must agree** (own exact calculation: 50/50 chance, two-sided, 5% level; not from a source):

| Listeners with a clear choice | Must choose the same version | Chance of finding it if 80% truly prefer it |
|---|---|---|
| 5 or fewer | not possible | 0% |
| 6 | 6 | 26% |
| 8 | 8 | 17% |
| 10 | 9 | 38% |
| 12 | 10 | 56% |
| 20 | 15 | 80% |

- **The same table also works for ONE person across different clips.** If one listener picks the same version in 10 of 12 different pairs, that person has a steady preference. It says nothing about people in general. This is the only fair statistic with 2 to 5 listeners, and it is why each person should hear at least 10 to 12 different pairs.
- So a result of "no clear winner" with 12 people does not mean that the versions are equal.
- **Suggested plan for 2 to 12 people:**
  1. Choose 10 to 12 recordings before listening: a mix of quiet, noisy, weak, unfinished and good ones. Do not use recordings on which the method was tuned.
  2. Make pairs with the same loudness, a random left/right order for each person, and neutral names.
  3. Repeat 2 pairs with the sides swapped to see whether a person answers steadily.
  4. Add 1 or 2 pairs with an obvious answer to check that the sound works.
  5. Ask two separate questions: "Which do you like more?" and "Which is closer to what the person was trying to do?" Include "No difference".
  6. With 12 clips of 20 seconds played twice each way, listening alone takes about 16 minutes, so 10 to 12 pairs fills one session. The two extra checks need shorter clips or a break.
  7. Report every person's count, a range (95% interval) and all ties. Fix the main question before starting.
- **With 2 to 4 people,** call it a fault check: list what they noticed, report each person's own count, and make no claim about people in general.
- **The singers themselves are a separate group.** They know what they meant, and may dislike their own recorded voice. Do not mix their answers with those of outside listeners.
- **Preference is only half of the pass rule.** The other half is how well notes, key and beat can be read from the hand-over file, and that can be measured on many recordings without listeners.

### Gaps
- No standard was found for preference tests with fewer than 10 listeners. The plan above adapts larger-test advice.
- MUSHRA (ITU-R BS.1534) was not studied in depth; it is made for grading several versions against a known good reference, which repaired humming often lacks.
