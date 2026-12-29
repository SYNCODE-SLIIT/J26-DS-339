"""Build the research dashboard data and a standalone copy.

python tools/build_dashboard.py
  -> results/dashboard/dashboard_data.json          (served at /api/dashboard)
  -> Component1_Research_Dashboard.html             (one file, opens without the server; no audio or recording)

Every chart number is read from a result file; a missing file or key stops the build.
Dated history rows and status words are written by hand and name the document they come from.
"""
import json, re
from pathlib import Path
R = Path(__file__).resolve().parents[1]; W = R.parent; B = W / "deliverables" / "benchmarks"; USED = []

def J(p):
    USED.append(p.relative_to(W).as_posix()); return json.loads(p.read_text(encoding="utf-8"))
rel = lambda p: p.relative_to(W).as_posix()
pt = lambda s, v, lo=None, hi=None: dict(s=s, v=v, lo=lo, hi=hi)
pct = lambda x: f"{100 * x:.1f}%"
def ci(x, k=1, d=1): return f"{k * x[0]:+.{d}f} [{k * x[1]:+.{d}f}, {k * x[2]:+.{d}f}]"

iv = J(R / "results/note_repair/intervals.json")["cells"]; au = J(R / "results/note_repair/audio_check.json")
sen = J(R / "results/input_sensitivity/pilot.json"); sup = J(R / "results/input_sensitivity/supplement.json"); kg = J(R / "results/input_sensitivity/key_guess.json")
rq = J(W / "results/studio/context/rq2a_results.json"); assert rq["verdict_key_given_beats_guess"] == "supported"; ra = rq["all_tracks"]; sure = [r for r in rq["rows"] if not r["skipped"] and not r["asked"]]
w3 = J(B / "w3_public_heldout_results.json"); aic = J(B / "aic_dev_evaluation_v0.3.json")["vocadito"]; ch = J(B / "downstream_harmony_impact.json")
nfr = J(B / "nfr_and_gate_audit.json"); r2 = J(B / "r2_weight_matched_control_results.json"); r4 = J(B / "r4_delivered_wav_benchmark.json")
p4 = J(R / "results/phase4_v2_1/phase4_v2_1_results.json")
LOG = R / "results/review_2026-12-22/check2_models_vs_trivial.log"; USED.append(rel(LOG)); LOG3 = R / "results/review_2026-12-22/check3_target_alignment.log"; USED.append(rel(LOG3))
val = {}
for l in LOG.read_text(encoding="utf-8").splitlines():
    m = re.match(r"(\w+)(?: (\d+))? \([\d., ]+\) \(([\d.]+),", l)
    if m: val.setdefault(m[1], []).append(float(m[3]))
assert len(val["zero"]) == 1 and all(len(val[k]) == 3 for k in ("entangled", "bpdr_bigru", "bpdr_cnn_bigru"))
LOG4 = R / "results/review_2026-12-22/check4_label_correct_learnability.log"; USED.append(rel(LOG4))
fixed = dict((k, float(v)) for k, v in re.findall(r"'(\w+)': ([\d.]+)", re.search(r"MEAN over singers (.+)", LOG4.read_text(encoding="utf-8"))[1]))
same_vowel, time_off, _ = map(float, re.search(r"MEAN \[([\d. ]+)\]", LOG3.read_text(encoding="utf-8"))[1].split())

# ---- charts -------------------------------------------------------------
ev, ek = iv["M02|as_recorded|context"], iv["M02|as_recorded|context_known_key"]
chg = lambda c: (100 * c["change"], *[100 * z for z in c["change_ci95"]])
people = [("M02", "Evaluation singer")] + [(p, "Development") for p in ("F01", "F04", "M01", "F05", "F02", "F03")]
S = {"guess": dict(name="Note repair, key guessed", color=1), "key": dict(name="Note repair, key known", color=2), "old": dict(name="Old pipeline", color=3), "in": dict(name="Unchanged", color=0)}
charts = {
 "repair_people": dict(title="Change in right notes after repair, real humming", unit="points", ref=dict(v=0, label="no change"), series=[S["guess"], S["key"], S["old"]],
    rows=[dict(label=p, sub=f"{role}, {iv[f'{p}|as_recorded|context']['clips']} clips", points=[pt(s, *chg(iv[f"{p}|as_recorded|{m}"])) for s, m in ((S["guess"]["name"], "context"), (S["key"]["name"], "context_known_key"), (S["old"]["name"], "current_pipeline"))]) for p, role in people],
    note="A right note is within 50 cents of the intended note. Lines are 95% intervals from resampling clips within one person, so they say nothing about new singers. Development singers helped choose the method; M02 did not, but was looked at twice. Key known means the computer was given the true key; no person has yet heard a key and sung in it. Measured on the pitch curve, not on finished audio.", source="bpdr_sts/results/note_repair/intervals.json"),
 "repair_words": dict(title="Right notes in real audio, before and after", unit="%", domain=[30, 100], series=[S["in"], S["guess"], S["key"], S["old"]],
    rows=[dict(label=l, sub=f"{au[k]['input']['clips']} clips", points=[pt(s, 100 * au[k][m]["right_note"]) for s, m in (("Unchanged", "input"), (S["guess"]["name"], "note_repair"), (S["key"]["name"], "note_repair_known_key"), (S["old"]["name"], "old_pipeline"))]) for k, l in (("hum_real", "Real humming"), ("words_original", "Sung words, good singing"), ("words_mild", "Sung words, made mildly bad"), ("words_bad", "Sung words, made very bad"))],
    note="Small samples with no intervals. Bad singing is simulated by a computer. The sung-word labels are the notes as sung, which favours leaving audio unchanged.", source="bpdr_sts/results/note_repair/audio_check.json"),
}
V = w3["vocadito_heldout_note_f1_15_singers"]; n9 = w3["vocadito_strict_untouched_9_singers"]
names = {"pyin_4096": "Shared pYIN tracker (start point)", "pesto_notes_from_track": "PESTO tracker", "pyin_2048": "pYIN with a shorter window", "heuristic_05_5": "Simple note rule", "studio_v1": "Learned boundary model + rule"}
charts["notes_f1"] = dict(title="Note-finding accuracy (F1) on 15 held-out singers", unit="", digits=2, domain=[.2, .85], series=[dict(name="Note F1", color=1)], ref=dict(v=V["human_a1_vs_a2_ceiling"][0], label="two people agree"),
    rows=[dict(label=l, points=[pt("Note F1", *V["methods"][k])]) for k, l in names.items()], note="Lines are 95% intervals over singers. The dashed line is how well two human annotators agree with each other.", source=rel(B / "w3_public_heldout_results.json"))
charts["notes_gain"] = dict(title="What the learned model adds (F1 difference)", unit="", digits=3, ref=dict(v=0, label="no gain"), series=[dict(name="Difference", color=1)],
    rows=[dict(label=l, sub=s, points=[pt("Difference", *d)]) for l, s, d in (("Over PESTO", "15 singers", V["diffs"]["studio_v1_minus_pesto"]), ("Over the simple rule", "15 singers", V["diffs"]["studio_v1_minus_heuristic"]), ("Over PESTO", "9 never-touched singers", n9["diffs"]["studio_v1_minus_pesto"]), ("Over the simple rule", "9 never-touched singers", n9["diffs"]["studio_v1_minus_heuristic"]))],
    note="The model clearly beats PESTO, but its gain over a simple rule is not established.", source=rel(B / "w3_public_heldout_results.json"))
H = w3["r2_3arm_public_heldout_stratified"]["parselmouth_rendered"]; arm = H["arms_positive_mae_cents"]
charts["bpdr_error"] = dict(title="Error left after correcting a 25-cent mistake", unit="cents", domain=[0, 28], ref=dict(v=25, label="did nothing"), series=[dict(name="Error left", color=1)],
    rows=[dict(label=l, points=[pt("Error left", *arm[k])]) for k, l in (("bpdr", "BPDR"), ("augmentation_only", "Augmentation only"), ("frame_only", "Frame only"))], note="Lower is better. 20 held-out singers from two public datasets. A useful method would be near zero.", source=rel(B / "w3_public_heldout_results.json"))
dd = H["paired_positive_diffs"]; neg = lambda x: (-x[0], -x[2], -x[1])
trivial = [("Always answer the middle note", "zero"), ("Copy the speech", "copy"), ("Half of the speech movement", "half")]; mods = [("Ordinary model", "entangled"), ("BPDR model", "bpdr_bigru"), ("BPDR hybrid model", "bpdr_cnn_bigru")]
charts["sts"] = dict(title="Pitch error when guessing a song's tune from speech", unit="semitones", digits=2, domain=[2.2, 3.0], series=[dict(name="No training", color=0), dict(name="Trained (mean of 3 seeds, line = range)", color=1)],
    rows=[dict(label=l, points=[pt("No training", val[k][0])]) for l, k in trivial] + [dict(label=l, points=[pt("Trained (mean of 3 seeds, line = range)", sum(val[k]) / 3, min(val[k]), max(val[k]))]) for l, k in mods],
    note=f"Lower is better. 8 validation clips. The axis starts at 2.2. The training targets were also wrong: only {100 * same_vowel:.0f}% matched the right vowel, and they were about {time_off:.1f} seconds off.", source=rel(LOG))
A = aic["curves"]["oracle_A1"]; k3 = lambda m: next(q for q in A[m] if q["k"] == 3); t2 = aic["t2_stopping_rule_endpoint_b"]
qn = {"none": "Ask nothing", "random": "3 random questions", "lowest_confidence": "3 least-sure notes", "stopping_rule": "Stop when sure enough"}
charts["ask"] = dict(title="Note F1 after asking the singer (simulated answers)", unit="", digits=3, domain=[.56, .70], series=[dict(name="Note F1", color=1)],
    rows=[dict(label=l, sub=f"{k3(m)['mean_questions'][0]:.1f} questions", points=[pt("Note F1", *k3(m)["note_f1"])]) for m, l in qn.items()], note="A computer answered perfectly in place of a person. 14 singers, development data.", source=rel(B / "aic_dev_evaluation_v0.3.json"))
C = ch["paired_minus_pyin_4096"]
charts["chords"] = dict(title="Change in chord agreement against the start point", unit="points", ref=dict(v=0, label="no change"), series=[dict(name="Change", color=1)],
    rows=[dict(label=l, points=[pt("Change", *[100 * z for z in C[k]])]) for k, l in (("pesto_notes_from_track", "PESTO notes"), ("studio_v1", "Learned model + rule"), ("studio_v1_aic_k3_oracle", "Learned model + 3 questions"))], note="Every interval crosses zero, so no chord benefit is shown. 14 singers.", source=rel(B / "downstream_harmony_impact.json"))

sc = dict(sen["same_as_clean"], **{"none": sup["tempo_120_first_beat_wrong_by_half_to_3_5_beats"]["key_C"]["all"], "keyonly": sup["tempo_120_first_beat_wrong_by_half_to_3_5_beats"]["key_correct"]["all"]}); same = lambda c, m="planner": [100 * z for z in sc[c][m]]
SENS = [("none", "Nothing known", "key C, 120 BPM, wrong first beat"), ("key|7", "Key wrong by a fifth", ""), ("semitone|0.25", "25% of notes a semitone wrong", ""), ("bars|8", "Only 8 of 16 bars", ""), ("merge|0.25", "25% of notes joined", "missed boundary"),
        ("split|0.25", "25% of notes split", "extra boundary"), ("keyonly", "Only the key correct", "120 BPM, wrong first beat"), ("downbeat|1", "First beat one beat late", ""), ("jitter|0.05", "Small timing errors", "50 ms")]
charts["inputs"] = dict(title="How much of the chords stay the same after each input mistake", unit="%", domain=[0, 100], ref=dict(v=same("other")[0], label="a different song"), series=[dict(name="Team's chord planner", color=1), dict(name="Simple rule harmoniser", color=2)],
    rows=[dict(label=l, sub=s, points=[pt("Team's chord planner", *same(c)), pt("Simple rule harmoniser", *same(c, "rule"))]) for c, l, s in SENS],
    note=f"{sen['songs']} melodies, mostly with a clear major key. This shows change, not quality: the files have no chord labels, and beats and keys were fitted by a program. A wrong key hurts partly by design, because the planner names chords relative to the key. The dashed line is for the planner.", source="bpdr_sts/results/input_sensitivity/pilot.json")
charts["key_guess"] = dict(title="How often the older key guess, from note repair, matches the written tune", unit="%", domain=[0, 100], series=[dict(name="Same key", color=1)],
    rows=[dict(label=l, sub=f"{n} clips", points=[pt("Same key", 100 * v)]) for l, n, v in (("All clips", kg["clips"], kg["right"]), ("Method at least 80% sure", kg["when_confident_ge_0_8"]["clips"], kg["when_confident_ge_0_8"]["right"]), ("Method less sure", kg["when_not_confident"]["clips"], kg["when_not_confident"]["right"]), ("Only evaluation singer (M02)", kg["per_person"]["M02"][1], kg["per_person"]["M02"][0]))],
    note=f"{kg['people']} people, six of them used to develop the method. The key of the written tune is also an estimate, made with the same key profiles, not a human label. No intervals. The main app uses a newer method: on held-out singers it was right in {sum(r['guess_right'] for r in sure)} of {len(sure)} clips when at least 80% sure.", source="bpdr_sts/results/input_sensitivity/key_guess.json")

charts["key_help"] = dict(title="Chords that match the reference, by how the key was found", unit="%", domain=[0, 100], series=[dict(name="Chords that match", color=1)],
    rows=[dict(label=l, sub=b, points=[pt("Chords that match", *[100 * z for z in ra["levels"][k]])]) for k, l, b in (("default_C", "Always C", "no information"), ("guess", "Guessed", "from the singing"), ("ask_unsure", "Guessed, asked when unsure", "simulated, 80% right answers"), ("key_given", "Known", "best case for capturing it"))],
    note=f"{ra['singers']} held-out public singers, {ra['windows']} clips, one run with the rule written first. The known key is also the reference key, so this is a best case. One tempo was assumed for every version. Compare the changes in the text, not only the overlapping bars.", source="results/studio/context/rq2a_results.json")

# ---- words that carry numbers are filled from the files --------------------
voc = p4["cross_domain_eval"]["vocadito"]; false_m = voc["status_counts"]["ACCEPT_MUSICALIZED"] / voc["n_tracks"]
G = nfr["gate_matrix"]; poly = G["polyphonic_2voice"]; lat = nfr["latency_nfr"]["full_20s_phrases"]
sig = [m for m, s in p4["paired_wilcoxon"]["bpdr_best_vs_entangled"].items() if s.get("p_value") is not None and s["p_value"] < .05]; nm = len(p4["paired_wilcoxon"]["bpdr_best_vs_entangled"]); assert not sig
fit = r2["fit_health"]; yin = r4["headline_metrics"]["parselmouth_yin_realised_shift_abs_error_cents"]; broke = au["words_original"]["note_repair"]["good_notes_broken"]
broke_key = au["words_original"]["note_repair_known_key"]["good_notes_broken"]; n_words = au["words_original"]["clips"]; changed = au["words_original"]["new_routes"].get("ACCEPT_NOTES_REPAIRED", 0); assert changed == n_words
questions = [
 dict(id="key", state="part", q="Does knowing the key help, and is it enough to ask the singer?", verdict="Knowing it helps. Asking when unsure was not shown to help",
   why=f"With the key known, chords matched the reference {ra['levels']['key_given'][0] * 100:.0f}% of the time, against {ra['levels']['guess'][0] * 100:.0f}% with a guessed key: {ci(ra['minus_guess']['key_given'], 100)} points. Asking when unsure changed it by {ci(ra['minus_guess']['ask_unsure'], 100)} points. Even perfect answers gave only {ci(ra['minus_guess']['ask_unsure_perfect'], 100)}.",
   test="Held-out public singers, through the team's own note finder and chord models. Answers were simulated.", next="Test the home chord and count-in with real singers after ethics approval. Then improve the notes: even with the right key, most chords still differ from those made with human notes.", charts=["key_help"]),
 dict(id="inputs", state="part", q="What do the other parts need most from the user's voice?", verdict="The right key first, then the right notes",
   why=f"If the key, tempo and first beat are all unknown and default values are used, only {same('none')[0]:.0f}% of the chords stay the same, about as bad as sending a different song ({same('other')[0]:.0f}%). With only the key correct it is {same('keyonly')[0]:.0f}%. Joining a quarter of the notes changes about {100 - same('merge|0.25')[0]:.0f}%. The older key guess matches the written tune on {100 * kg['right']:.0f}% of humming clips, but on only {100 * kg['per_person']['M02'][0]:.0f}% for the one evaluation singer.",
   test="One mistake at a time, sent through the team's real saved chord models.", next="The app now captures the key and beat while recording. Repeat the test with labelled chords.", charts=["inputs", "key_guess"]),
 dict(id="repair", state="part", q="Can we fix an untrained singer's wrong notes and keep their own tune?", verdict="Promising for humming, not shown for sung words",
   why=f"On the evaluation singer, right notes changed by {ci(chg(ev))} points when the key is guessed, which is not proven, and by {ci(chg(ek))} points when the key is known, which is clear. With sung words there is no gain yet, and {pct(broke)} of notes that were already right became wrong.",
   test="Compared with leaving the audio alone, the old pipeline and simple snapping to the nearest note.", next="Record untrained people singing words. Improve how notes are found inside words.", charts=["repair_people", "repair_words"]),
 dict(id="blind", state="no", q="Can small pitch errors be fixed without knowing the intended tune?", verdict="No, not usefully",
   why=f"BPDR beat both comparison models, but by only {-dd['bpdr_minus_augmentation_only'][0]:.2f} and {-dd['bpdr_minus_frame_only'][0]:.2f} cents. About {arm['bpdr'][0]:.0f} cents of a 25-cent error stay. An error that small looks like normal singing.",
   test=f"Three matched models, {fit['healthy_fits']} of {fit['total_fits']} trainings healthy, then 20 held-out singers from public data.", next="Report it as a negative result. The full rule in the proposal also needs a limit set by a pilot study, which has not happened.", charts=["bpdr_error"]),
 dict(id="notes", state="part", q="Can we find the singer's notes more accurately?", verdict="Yes, but mostly from simple changes",
   why=f"The learned model beats the PESTO tracker by {ci(V['diffs']['studio_v1_minus_pesto'], d=3)} F1. Over a simple rule its gain is {ci(V['diffs']['studio_v1_minus_heuristic'], d=3)}, which is not established. A shorter analysis window alone gives {ci(V['diffs']['pyin2048_minus_pyin4096'], d=3)}.",
   test="15 held-out singers, with 9 that no earlier check had touched, against human notes.", next="Pass the window-size finding to the melody part of the project.", charts=["notes_f1", "notes_gain"]),
 dict(id="ask", state="part", q="Can the app ask the singer a few questions to get the notes right?", verdict="Works in simulation only",
   why=f"A stopping rule cut questions from 3 to {k3('stopping_rule')['mean_questions'][0]:.2f} per recording, with a small loss of {ci(t2['delta_note_f1_stopping_minus_lowest_conf_k3'], d=4)} F1. No real person has answered yet.",
   test="The rule was frozen before one single run.", next="Try it with real people after ethics approval.", charts=["ask"]),
 dict(id="speech", state="no", q="Can a model turn speech into the song's real tune?", verdict="No, simple guesses did better",
   why=f"All nine trained models did worse than always answering the middle note. BPDR and the ordinary model did not differ on any of {nm} measures. Wrong training targets are not the only reason: with corrected ones, speech and sung pitch barely move together (correlation {fixed['corr']:.2f}), and the best simple model scores {min(fixed['ridge'], fixed['gbm']):.2f} against {fixed['zero']:.2f} for a constant answer.",
   test="Three model designs with three seeds each, compared with answers that need no training.", next="Keep speech as a side feature that makes a likely tune. Do not claim it finds the real one.", charts=["sts"]),
 dict(id="chords", state="open", q="Do better notes give better chords?", verdict="Too few singers to tell", why="Chord agreement moved by about 3 points, but the uncertainty is much larger than that.", test="14 singers, using the project's own chord step. Every version was given the same key and tempo.", next="Measure again after the parts are joined.", charts=["chords"]),
]
criteria = [
 dict(t="Capturing the key and beat while recording gives better chord input than guessing, with the 95% interval above zero", s="doing", e=f"Built. In the best case, a known key gives {ci(ra['minus_guess']['key_given'], 100)} points over guessing. No real singer has used it yet."),
 dict(t="A new recording goes through all four parts, with no saved data standing in", s="done", e="Works in the main app for uploaded files and a simulated microphone. Short tunes are repeated to fill 16 bars. How good the chords are has not been measured."),
 dict(t="Good singing is not harmed: at most 5% of right notes become wrong (proposed limit)", s="fail", e=f"Note repair broke {pct(broke)} of right notes with the key guessed and {pct(broke_key)} with it known, in {n_words} clips of good sung words. So it stays out of the main app."),
 dict(t="One demo works with a live microphone by 31 December, with its speed measured", s="doing", e="The first real recording worked but showed three faults, which are fixed. The count-in and chords still need a try with a real microphone."),
 dict(t="The BPDR idea has a written verdict under its own rule", s="doing", e="Tested on public held-out singers: too small to be useful. The pilot-based limit is missing."),
 dict(t="Real people: untrained singers get more right notes, and a blind listening test is done", s="blocked", e="Waits for ethics approval. A draft study plan is written."),
 dict(t="The January presentation is ready, and every chart number traces to a saved result file", s="doing", e=""),
]
D, P, N = "done", "plan", "gap"
timeline = [
 dict(m="June to August 2026", k=N, t="No dated record found for this component", d="Add your own notes here if you have them.", src="git history and logbook"),
 dict(m="September 2026", k=D, t="Proposal signed, first data checked", d="Proposal signed on 14 September. The Vocadito singing data was split by singer.", src="proposal; logbook"),
 dict(m="October 2026", k=D, t="Data pipeline and first models", d="Built data preparation, pitch correction with undo, and the first Transformer. It made almost no correction on real voices.", src="logbook, 12 to 23 October"),
 dict(m="10 to 13 November", k=D, t="Vocal Rescue Studio, and a change of direction", d="Built the Studio. Found that a window setting explained most of the tracker gap. Stopped blind pitch repair and moved to finding note boundaries.", src="logbook; decision register D09 to D12"),
 dict(m="15 to 24 November", k=D, t="Fair BPDR test and asking the singer", d="All 12 matched trainings were healthy and BPDR still did not pass. Started the question-asking app.", src="feasibility review, section 15"),
 dict(m="29 to 30 November", k=D, t="Held-out tests and an evidence audit", d="Tested on public singers never used in training. Withdrew results that did not hold up.", src="decision and deviation log"),
 dict(m="11 December", k=N, t="Planned decision point, no recorded decision found", d="The plan was to keep a passing method or report the failed idea. Add the decision here if it was made.", src="studio build plan"),
 dict(m="13 December", k=D, t="Speech-to-singing experiments", d="Tried a second way of using BPDR, with a three-way app.", src="final research report"),
 dict(m="22 December", k=D, t="Review, corrected goal and note repair", d="Found that the speech models lose to simple guesses. Built note repair. Then read the whole project, tested what the chord models need, wrote a wider design and built it: count-in, home chord, tapping and chords in the main app.", src="final research report; Component 1 design"),
 dict(m="By 31 December", k=P, t="Demo ready", d="Test the live microphone and choose one demo path.", src="studio build plan"),
 dict(m="January 2027", k=P, t="Presentation, ethics gate, freeze", d="15 January is a proposed date for ethics approval, from a draft plan that is not yet approved. Without approval, the proposal's fallback is a pilot-size report.", src="debate room draft plan, section 8; proposal, page 16"),
 dict(m="January to February", k=P, t="Pilot and joining the parts", d="Pilot plan: 8 adults with 6 phrases each. Connect to the melody and chord parts.", src="proposal, pages 16 and 36"),
 dict(m="February to March", k=P, t="Final test and listening study", d="New singers, frozen settings, blind listeners.", src="proposal, page 36"),
 dict(m="March to April", k=P, t="Thesis and paper", d="Write up both the working parts and the negative results.", src="proposal, page 36"),
]
actions = [
 dict(who="You", when="Before 31 December", t="Try the count-in with a real microphone", d="Use the count-in, sing 8 bars of a tune that goes up and down, and listen to the chords."),
 dict(who="You, Vishwa and Pasan", when="Before 31 December", t="Agree the new hand-off", d="May Component 1 capture and pass on key, tempo and first beat? Is an 8-bar take, repeated to 16, acceptable?"),
 dict(who="You", when="Now", t="Start the ethics application", d="It blocks real recordings, the pilot and the listening test. A draft study plan is ready to edit."),
 dict(who="You and supervisor", when="January", t="Agree the new goal in writing", d="The logbook has no supervisor feedback recorded. The goal is now to make any voice useful to the other parts."),
 dict(who="You", when="After approval", t="Record untrained people singing a song everyone knows", d="Words, not only humming. 10 to 15 seconds each, with consent."),
 dict(who="Development", when="After recordings", t="Improve note finding inside words", d="This is where note repair fails today."),
 dict(who="Everyone", when="Demo", t="Use the main app for chords, not the chord player in this research app", d="Here the chords can clash with a repaired tune: once the tune was in B minor and the chord step chose A# major."),
]
withdrawn = [
 dict(t="Pitch repair from 39.86 to 9.28 cents", d="The answer leaked into the input.", src="decision log, item 5"),
 dict(t="First question-asking run (v2.2)", d="Void. Replaced by one frozen run.", src="decision log, item 2"),
 dict(t="VocalSet natural pitch check", d="The files held scales, not single notes.", src="open benchmarks file"),
 dict(t="December listening audit", d="No named listener or method was recorded.", src="final research report, section 6"),
]
limits = [
 f"The older automatic detector gave {pct(false_m)} of clean singing clips a new tune, above its 5% limit. This app avoids that by asking whether you are singing or speaking.",
 f"{poly['accepted_without_polyphony_gate']} of {poly['n']} recordings with two voices were accepted, so the app cannot tell when more than one person sings.",
 "No human listening study has been done, so nothing here says how natural the audio sounds.",
 "Bad singing in the tests is simulated by a computer.",
 "Speech tests reuse songs that also appear in training for 10 of 12 test clips.",
]
faq = [
 dict(q="You stopped blind pitch repair in November. Why repair notes now?", a="The November work tried to fix errors of about 25 cents, which look like normal singing. Note repair targets larger errors and uses the key and the whole tune. It should be logged as a new decision."),
 dict(q="Does the app need the singer to know the key?", a="No. It can guess the key. Choosing one is optional, and it works better when the singer hears the key first."),
 dict(q="The proposal says speech will not become a melody. Why is it there?", a="It is an extra experiment outside the proposal, and it did not find real tunes. It is not the main claim."),
 dict(q="Is the held-out test the one in the proposal?", a="No. The proposal planned recordings from participants. Without ethics approval, public singers were used instead."),
]
engineering = [
 dict(v=f"{lat['p95_s']:.1f} s", l="for 95% of 20-second phrases", d="Main Studio, target 30 s"), dict(v=f"{nfr['studio_validate_96_post_fix']['n_rejected']} of {nfr['studio_validate_96_post_fix']['n_total']}", l="good recordings refused", d="Main Studio"),
 dict(v=f"{yin[0]:.1f} cents", l="error when moving a note", d="Main Studio, checked by a second tracker"),
]
criteria[6]["e"] = f"This page is built from {len(set(USED))} result files, and a missing file stops the build. A demo script is written. Slides and practice are still to do."
data = dict(updated="22 December 2026", goal="Turn any raw vocal recording into input that the melody and chord parts can use, say how sure we are, and say honestly when a recording cannot be used.",
    summary="The project is past its midpoint. A recording now reaches the chord models with its key and beat. Knowing the key helps the chords in tests, but no real singer has used the app yet. Helping weak singers is one case, not the whole goal.",
    questions=questions, criteria=criteria, charts=charts, timeline=timeline, actions=actions, withdrawn=withdrawn, limits=limits, faq=faq, engineering=engineering, sources=sorted(set(USED)))

if __name__ == "__main__":
    out = R / "results/dashboard"; out.mkdir(parents=True, exist_ok=True); s = json.dumps(data, ensure_ascii=False, indent=1)
    (out / "dashboard_data.json").write_text(s, encoding="utf-8")
    html = (R / "web/index.html").read_text(encoding="utf-8"); mark = "const EMBEDDED = null;"; assert html.count(mark) == 1
    (R / "Component1_Research_Dashboard.html").write_text(html.replace(mark, "const EMBEDDED = " + s.replace("</", "<\\/") + ";"), encoding="utf-8")
    for q in questions: print(q["id"], "|", q["verdict"], "|", q["why"])
    print(len(data["sources"]), "source files"); print(criteria[2]["e"])
