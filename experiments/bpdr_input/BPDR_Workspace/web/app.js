// Harmony Lab · Vocal check (Component 1). Plain ES module, no build step.
// Flow: 1 Sing -> 2 Check -> 3 Is this your tune? -> 4 Ready.

const MAX_SECONDS = 20;
const SESSION_KEY = "c1.session";
const CONSENT_KEY = "c1.consent";

const $ = (id) => document.getElementById(id);
const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const state = {
  sid: null,
  step: 1,
  take: null,          // upload result for the current take
  verdict: null,
  questions: [],
  qi: 0,
  answers: [],
  centredIds: [],
  edits: [],
  duration: 0,
  recorder: null,
  recording: false,
  autoTrim: true,
  analysing: false,
  run: 0,              // counts takes, so a late answer never lands on a newer take
  capture: {},         // what was fixed before singing: home chord, speed, first beat, style
  context: null,
};

/* ---------------------------------------------------------------- helpers */

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === false || v == null) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    el.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return el;
}

function announce(msg) {
  const live = $("live");
  live.textContent = "";
  setTimeout(() => { live.textContent = msg; }, 30);
}

function banner(msg, kind = "err") {
  const b = $("banner");
  b.textContent = msg;
  b.className = `banner${kind === "ok" ? " ok" : ""}`;
  b.setAttribute("role", kind === "ok" ? "status" : "alert");
  b.hidden = false;
  announce(msg);
}
const clearBanner = () => { $("banner").hidden = true; };

function fmtTime(s) {
  s = Math.max(0, s || 0);
  const m = Math.floor(s / 60);
  const sec = Math.floor(s % 60);
  return `${m}:${String(sec).padStart(2, "0")}`;
}
const fmtSec = (s) => `${Number(s).toFixed(1)} s`;

const NOTE_NAMES = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"];
const noteName = (midi) => `${NOTE_NAMES[((midi % 12) + 12) % 12]}${Math.floor(midi / 12) - 1}`;

class ApiError extends Error {
  constructor(message, status) { super(message); this.status = status; }
}

async function api(url, opts = {}) {
  let res;
  try {
    res = await fetch(url, opts);
  } catch (_) {
    throw new ApiError("Can’t reach the server. Check that it is running and that you are online.", 0);
  }
  const raw = await res.text();
  let data = {};
  try { data = raw ? JSON.parse(raw) : {}; } catch (_) { data = { error: raw.slice(0, 200) }; }
  if (!res.ok) throw new ApiError(data.error || `Something went wrong (HTTP ${res.status}).`, res.status);
  return data;
}
const post = (url, body) => api(url, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body ?? {}),
});

function store(k, v) { try { v == null ? sessionStorage.removeItem(k) : sessionStorage.setItem(k, v); } catch (_) {} }
function load(k) { try { return sessionStorage.getItem(k); } catch (_) { return null; } }

/* ----------------------------------------------------------------- stepper */

const STEP_TITLES = { 1: "Sing or hum a short phrase", 2: "Checking your take", 3: "Is this your tune?", 4: "Your melody is ready" };

function setStep(n, focusId) {
  state.step = n;
  for (let i = 1; i <= 4; i++) $(`step-${i}`).hidden = i !== n;
  document.querySelectorAll("#steps li").forEach((li) => {
    const s = Number(li.dataset.step);
    li.classList.toggle("done", s < n);
    if (s === n) li.setAttribute("aria-current", "step"); else li.removeAttribute("aria-current");
  });
  const target = $(focusId || `h-${n}`);
  if (target) target.focus({ preventScroll: true });
  window.scrollTo({ top: 0, behavior: reduceMotion ? "auto" : "smooth" });
  announce(STEP_TITLES[n]);
}

/* ------------------------------------------------------------ session setup */

async function ensureSession() {
  if (state.sid) return state.sid;
  const res = await post("/api/sessions", { consent: true });
  state.sid = res.session_id;
  store(SESSION_KEY, state.sid);
  $("btn-delete-header").hidden = false;
  return state.sid;
}

function resetTake() {
  for (const id of ["player", "clip-audio", "preview-audio", "final-audio", "speech-audio", "tap-audio", "chords-audio"]) {
    const a = $(id); if (a) { a.pause(); a.removeAttribute("src"); a.load(); }
  }
  state.run += 1; state.capture = {}; state.context = null; $("step-key").hidden = true; $("tap-box").hidden = true;
  state.take = null; state.verdict = null; state.questions = []; state.qi = 0;
  state.answers = []; state.centredIds = []; state.edits = [];
  $("preview-panel").hidden = true;
  $("capture-area").hidden = false;
  $("trim-box").hidden = true;
  $("clip-warning").hidden = true;
  $("btn-check").hidden = false;
  $("file-upload").value = "";
  $("cards").hidden = true; $("review").hidden = true; $("ask").hidden = false;
  $("nothing-unclear").hidden = true;
  $("receipt").open = false;
  setMeter(0, 0, "Press record, then sing or hum.");
  $("rec-timer").innerHTML = "0:00 <span class=\"muted\">/ 0:20</span>";
}

/* ----------------------------------------------------------------- consent */

function setCaptureEnabled(on) {
  $("btn-record").disabled = !on;
  $("btn-hear-start").disabled = !on;
  $("btn-room").disabled = !on;
  $("btn-load-example").disabled = !on;
  $("file-upload").disabled = !on;
  $("upload-label").setAttribute("aria-disabled", on ? "false" : "true");
}

$("consent").addEventListener("change", (e) => {
  store(CONSENT_KEY, e.target.checked ? "1" : null);
  setCaptureEnabled(e.target.checked);
});

/* --------------------------------------------------------------- recording */

function encodeWAV(chunks, sampleRate) {
  const total = chunks.reduce((n, c) => n + c.length, 0);
  const buffer = new ArrayBuffer(44 + total * 2);
  const view = new DataView(buffer);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
  str(0, "RIFF"); view.setUint32(4, 36 + total * 2, true); str(8, "WAVE"); str(12, "fmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true); str(36, "data"); view.setUint32(40, total * 2, true);
  let off = 44;
  for (const c of chunks) {
    for (let i = 0; i < c.length; i++, off += 2) {
      const v = Math.max(-1, Math.min(1, c[i]));
      view.setInt16(off, v < 0 ? v * 0x8000 : v * 0x7fff, true);
    }
  }
  return { blob: new Blob([buffer], { type: "audio/wav" }), seconds: total / sampleRate };
}

function micErrorMessage(err) {
  if (err && err.code === "INSECURE") return "Recording needs a secure connection (https or localhost). You can still upload a WAV file.";
  if (err && err.code === "UNSUPPORTED") return "This browser can’t record audio. Try a current Chrome, Edge, Firefox or Safari, or upload a WAV file.";
  switch (err && err.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "Microphone access is blocked. Allow it from the address bar and try again, or upload a WAV file instead.";
    case "NotFoundError":
    case "OverconstrainedError":
      return "No microphone was found. Connect one and try again, or upload a WAV file.";
    case "NotReadableError":
      return "Another app seems to be using the microphone. Close it and try again.";
    default:
      return "The microphone could not be started. You can upload a WAV file instead.";
  }
}

/* Home chord, then four clicks, on the audio clock. Returns the time of beat 1. All sound ends before the recording is kept. */
function playCountIn(ctx, tonic, mode, bpm) {
  const beat = 60 / bpm, t0 = ctx.currentTime + 0.15, chordLen = Math.max(1.2, 2 * beat);
  const note = (freq, at, len, gain, type = "triangle") => {
    const o = ctx.createOscillator(), g = ctx.createGain();
    o.type = type; o.frequency.value = freq;
    g.gain.setValueAtTime(0, at); g.gain.linearRampToValueAtTime(gain, at + 0.01); g.gain.setValueAtTime(gain, at + len * 0.6); g.gain.linearRampToValueAtTime(0, at + len);
    o.connect(g); g.connect(ctx.destination); o.start(at); o.stop(at + len + 0.02);
  };
  const root = 48 + (tonic > 6 ? tonic - 12 : tonic);      // so Low (A) really is below Middle (C) and High (F)
  [0, mode === "minor" ? 3 : 4, 7, 12].forEach((i) => note(440 * 2 ** ((root + i - 69) / 12), t0, chordLen, 0.09));
  const clicks = t0 + chordLen + 0.1;
  for (let i = 0; i < 4; i++) note(i ? 1100 : 1500, clicks + i * beat, 0.05, 0.25, "square");
  return clicks + 4 * beat;
}
const wantsCount = () => document.querySelector('input[name="start"]:checked').value === "count";
function setupChoice() {
  return { tonic_pc: Number($("set-height").value), mode: $("set-mode").value, tempo_bpm: Number($("set-speed").value) };
}
document.querySelectorAll('input[name="start"]').forEach((r) => r.addEventListener("change", () => {
  $("count-options").hidden = !wantsCount();
  $("setup-note").textContent = wantsCount()
    ? "You hear your home chord, then four clicks. Start singing after the fourth click and keep that speed. This tells the next stages your key and beat, so they do not have to guess."
    : "Sing any way you like. We will guess your home note, and you can check it afterwards. We will guess your beat too, and you can correct it by tapping. For the best chords, use the count-in.";
}));
$("btn-hear-start").addEventListener("click", async () => {
  const b = $("btn-hear-start"); b.disabled = true;
  const ctx = new AudioContext(), c = setupChoice();
  try { await ctx.resume(); const end = playCountIn(ctx, c.tonic_pc, c.mode, c.tempo_bpm); await new Promise((r) => setTimeout(r, (end - ctx.currentTime) * 1000)); } finally { await ctx.close(); b.disabled = false; }
});

async function startMic(maxSeconds, onFrame, onAutoStop, countIn = null) {
  const local = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
  if (!window.isSecureContext && !local) { const e = new Error("insecure"); e.code = "INSECURE"; throw e; }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !window.AudioWorkletNode) {
    const e = new Error("unsupported"); e.code = "UNSUPPORTED"; throw e;
  }
  // Echo cancellation, noise suppression and auto gain are off: they change the pitch evidence.
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
  });
  const ctx = new AudioContext();
  try {
    await ctx.resume();
    await ctx.audioWorklet.addModule("/static/audio-worklet.js");
  } catch (e) {
    stream.getTracks().forEach((t) => t.stop());
    await ctx.close();
    throw e;
  }
  const source = ctx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(ctx, "pcm-recorder-processor");
  const mute = ctx.createGain();
  mute.gain.value = 0;                      // keep the graph alive without playing the mic back
  const chunks = [];
  let peak = 0, maxPeak = 0, n = 0;
  // With a count-in, keep sound only from half a beat before beat 1, so neither the chord nor a click is in the recording.
  let beatOne = null, keepFrom = 0, firstKept = null;
  if (countIn) { beatOne = playCountIn(ctx, countIn.tonic_pc, countIn.mode, countIn.tempo_bpm); keepFrom = beatOne - 30 / countIn.tempo_bpm; }
  node.port.onmessage = (ev) => {
    if (ev.data.time < keepFrom) return;
    if (firstKept === null) firstKept = ev.data.time;
    chunks.push(ev.data.samples);
    n += ev.data.samples.length;
    peak = Math.max(peak * 0.9, ev.data.peak);
    if (ev.data.peak > maxPeak) maxPeak = ev.data.peak;
  };
  source.connect(node); node.connect(mute); mute.connect(ctx.destination);

  let finished = false;
  const tick = setInterval(() => {
    // Elapsed time is measured in captured audio, so the 20 s cap is exactly 20 s of sound.
    const el = n / ctx.sampleRate;
    onFrame(el, peak, maxPeak, beatOne === null ? 0 : beatOne - ctx.currentTime);
    if (el >= maxSeconds && !finished) onAutoStop();
  }, 60);
  stream.getAudioTracks()[0].addEventListener("ended", () => { if (!finished) onAutoStop(); });

  const stop = async () => {
    if (finished) return null;
    finished = true;
    clearInterval(tick);
    source.disconnect(); node.disconnect();
    stream.getTracks().forEach((t) => t.stop());
    const rate = ctx.sampleRate;
    // The singer hears each click a little late (speaker delay), so their beat 1 is late by the same amount.
    const firstBeat = beatOne === null || firstKept === null ? null : beatOne - firstKept + (ctx.outputLatency || 0);
    await ctx.close();
    return { ...encodeWAV(chunks, rate), maxPeak, firstBeat };
  };
  return { stop };
}

function setMeter(level, maxPeak, text) {
  const pct = Math.min(100, Math.round(level * 100));
  const fill = $("meter-fill");
  fill.style.width = `${pct}%`;
  fill.classList.toggle("hot", level > 0.8 && maxPeak < 0.99);
  fill.classList.toggle("clip", maxPeak >= 0.99);
  $("meter").setAttribute("aria-valuenow", String(pct));
  if (text != null) $("meter-text").textContent = text;
}

function levelText(level, maxPeak) {
  if (maxPeak >= 0.99) return "Too loud: this take is clipping.";
  if (level < 0.02) return "Very quiet. Sing a little louder or move closer.";
  if (level < 0.08) return "A bit quiet.";
  if (level < 0.8) return "Good level.";
  return "Loud. Move back a little.";
}

$("btn-record").addEventListener("click", async () => {
  clearBanner();
  const btn = $("btn-record");
  if (state.recording) { await finishRecording(); return; }
  if (!$("consent").checked) { banner("Please tick the box about how your recording is handled first."); return; }
  try {
    state.countIn = wantsCount() ? setupChoice() : null;
    $("setup").disabled = true;
    state.recorder = await startMic(MAX_SECONDS, (el, peak, maxPeak, wait) => {
      if (wait > 0) {
        $("rec-timer").textContent = "Get ready…";
        const left = Math.ceil(wait / (60 / state.countIn.tempo_bpm));
        setMeter(0, 0, left > 4 ? "Listen: this is your home chord." : `Sing in ${left}…`);
        return;
      }
      $("rec-timer").innerHTML = `${fmtTime(Math.min(el, MAX_SECONDS))} <span class="muted">/ 0:20</span>`;
      setMeter(peak, maxPeak, levelText(peak, maxPeak));
      $("clip-warning").hidden = maxPeak < 0.99;
    }, () => finishRecording(), state.countIn);
    state.recording = true;
    btn.setAttribute("aria-pressed", "true");
    $("record-label").textContent = "Stop";
    announce("Recording started");
  } catch (err) {
    $("setup").disabled = false;
    banner(micErrorMessage(err));
  }
});

async function finishRecording() {
  if (!state.recording || !state.recorder) return;
  state.recording = false;
  const btn = $("btn-record");
  btn.setAttribute("aria-pressed", "false");
  $("record-label").textContent = "Start recording";
  const rec = state.recorder; state.recorder = null;
  $("setup").disabled = false;
  const out = await rec.stop();
  if (!out) return;
  if (out.seconds < 0.8) { setMeter(0, 0, "Press record, then sing or hum."); banner("That recording was too short. Press record and sing for at least a second."); return; }
  announce("Recording stopped");
  const fd = new FormData();
  fd.append("file", out.blob, "recording.wav");
  const fixed = state.countIn && out.firstBeat !== null
    ? { ...state.countIn, metre: 4, first_beat_s: Math.round(out.firstBeat * 1e4) / 1e4 } : {};
  await sendAudio({ body: fd, label: "Your recording", capture: fixed });
}

/* Room check: 3 s of silence */
$("btn-room").addEventListener("click", async () => {
  clearBanner();
  const btn = $("btn-room");
  if (!$("consent").checked) { banner("Please tick the box about how your recording is handled first."); return; }
  btn.disabled = true; btn.textContent = "Listening… stay silent";
  let rec = null;
  try {
    let stopNow;
    const done = new Promise((r) => { stopNow = r; });
    rec = await startMic(3.0, () => {}, () => stopNow());
    await done;
    const out = await rec.stop();
    await ensureSession();
    const fd = new FormData();
    fd.append("file", out.blob, "room.wav");
    const res = await api(`/api/sessions/${state.sid}/room`, { method: "POST", body: fd });
    const words = { good: "Quiet room", noisy: "Noisy room", too_loud: "Very loud room" }[res.verdict] || "Room checked";
    const box = $("room-result");
    box.hidden = false;
    box.className = `note ${res.verdict === "good" ? "ok" : "warn"}`;
    box.textContent = `${words}. ${res.tip || ""}`;
  } catch (err) {
    banner(err.name ? micErrorMessage(err) : err.message);
  } finally {
    btn.disabled = false; btn.textContent = "Listen to my room again";
  }
});

/* ------------------------------------------------------- upload and examples */

$("file-upload").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  clearBanner();
  const fd = new FormData();
  fd.append("file", file, file.name);
  await sendAudio({ body: fd, label: file.name });
});

$("btn-load-example").addEventListener("click", async () => {
  clearBanner();
  const name = $("example-select").value;
  if (!name) return;
  await sendAudio({
    body: JSON.stringify({ example_name: name }),
    headers: { "Content-Type": "application/json" },
    label: $("example-select").selectedOptions[0].textContent,
  });
});

async function loadExamples() {
  try {
    const res = await api("/api/examples");
    const sel = $("example-select");
    sel.replaceChildren(...res.examples.map((ex) => h("option", { value: ex.name, text: ex.label })));
    if (!res.examples.length) $("examples").hidden = true;
  } catch (_) { $("examples").hidden = true; }
}

async function sendAudio({ body, headers, label, capture = {} }) {
  state.capture = capture;      // an uploaded file has no captured key or beat
  try {
    await ensureSession();
    announce("Uploading your recording");
    const res = await api(`/api/sessions/${state.sid}/audio`, { method: "POST", body, headers });
    state.take = res;
    showPreview(res, label);
  } catch (err) {
    banner(err.message);
  }
}

function showPreview(res, label) {
  $("capture-area").hidden = true;
  $("preview-panel").hidden = false;
  $("preview-audio").src = res.input_wav_url;
  const trim = $("trim-box");
  trim.hidden = true;
  $("btn-check").hidden = false;

  if (res.technical_failure) {
    $("preview-meta").textContent = label;
    trim.hidden = false; trim.className = "note err";
    trim.textContent = `We couldn’t read this recording: ${res.error} Please record or upload another take.`;
    $("btn-check").hidden = true;
    return;
  }
  const clippedPct = (res.clipped_fraction || 0) * 100;
  $("preview-meta").textContent = `${label} · ${fmtSec(res.duration_s)}${clippedPct >= 1 ? ` · ${clippedPct.toFixed(0)}% of the sound is clipped` : ""}`;

  if (res.needs_trim_confirmation) {
    const ps = res.phrase_selection || {};
    trim.hidden = false; trim.className = "note warn";
    const over = !!ps.phrase_selected;
    const msg = over
      ? `Your recording is ${fmtSec(ps.original_duration_s)} long. We will use the clearest ${MAX_SECONDS} seconds (${fmtSec(ps.start_s)} to ${fmtSec(ps.end_s)}).`
      : `There is silence at the start or end of your recording. We will trim it before checking.`;
    const cb = h("input", { type: "checkbox", id: "chk-trim", checked: true, disabled: over });
    trim.replaceChildren(
      h("p", { text: msg }),
      h("label", { class: "keep" }, cb, over ? "Use this part (needed: the limit is 20 seconds)" : "Trim the silence"),
    );
  }
  $("btn-check").focus();
}

$("btn-redo").addEventListener("click", () => { clearBanner(); resetTake(); setCaptureEnabled($("consent").checked); $("h-1").focus(); });

/* ----------------------------------------------------------- step 2: check */

let pollTimer = null;

function startPolling() {
  const t0 = performance.now();
  pollTimer = setInterval(async () => {
    try {
      const job = await api(`/api/sessions/${state.sid}/job`);
      if (job.state === "queued") {
        const ahead = job.queue_ahead > 0 ? ` (${job.queue_ahead} ahead of you)` : "";
        showProgress(5, `Waiting for a free slot${ahead}`);
      } else if (job.state === "running") {
        showProgress(job.progress || 10, job.stage);
      }
    } catch (_) { /* the main request reports real errors */ }
    if ((performance.now() - t0) > 60000) $("progress-stage").textContent += " Still working…";
  }, 400);
}
function stopPolling() { clearInterval(pollTimer); pollTimer = null; }

function showProgress(pct, text) {
  $("progress-fill").style.width = `${pct}%`;
  $("progress").setAttribute("aria-valuenow", String(Math.round(pct)));
  if (text) $("progress-stage").textContent = text;
}

$("btn-check").addEventListener("click", runCheck);

async function runCheck() {
  if (state.analysing) return;
  state.analysing = true;
  clearBanner();
  const chk = $("chk-trim");
  state.autoTrim = chk ? chk.checked : true;
  setStep(2);
  $("progress-box").hidden = false;
  $("verdict").hidden = true;
  showProgress(3, "Starting…");
  startPolling();
  try {
    const res = await post(`/api/sessions/${state.sid}/analyze`, { intent: "unsure", strategy: "eig", k: 3, auto_trim: state.autoTrim,
      capture: { ...state.capture, genre: $("set-genre").value || null } });
    showProgress(100, "Done");
    state.verdict = res.verdict;
    renderVerdict(res.verdict);
  } catch (err) {
    renderVerdict({ status: "TECHNICAL_FAILURE", reasons: [err.message], guidance: [] });
  } finally {
    stopPolling();
    state.analysing = false;
  }
}

function renderVerdict(v) {
  $("progress-box").hidden = true;
  $("verdict").hidden = false;
  const ok = v.status === "ACCEPT_UNCHANGED" || v.status === "ACCEPT_PREPARED";
  const kind = ok ? "ok" : v.status === "RERECORD_REQUIRED" ? "warn" : "err";
  const icon = $("verdict-icon");
  icon.className = `verdict-icon ${kind}`;
  icon.textContent = ok ? "✓" : v.status === "RERECORD_REQUIRED" ? "!" : "×";
  const title = {
    ACCEPT_UNCHANGED: "Good take. We will use it as you recorded it.",
    ACCEPT_PREPARED: "Good take. We lightly cleaned it up.",
    RERECORD_REQUIRED: "Please record this one again.",
    TECHNICAL_FAILURE: "We couldn’t use that recording.",
  }[v.status] || "Check finished.";
  $("verdict-title").textContent = title;
  $("verdict-meta").textContent = `Status ${v.status}${v.processing_elapsed_s != null ? ` · checked in ${v.processing_elapsed_s} s` : ""}`;

  const reasons = (v.reasons || []).map((r) => h("li", { text: r }));
  (v.advisories || []).forEach((a) => reasons.push(h("li", { class: "muted", text: a })));
  $("verdict-reasons").replaceChildren(...reasons);

  const g = $("verdict-guidance");
  if (v.guidance && v.guidance.length) {
    g.hidden = false;
    g.replaceChildren(h("strong", { text: "What to do" }), h("ul", { class: "reasons" }, v.guidance.map((x) => h("li", { text: x }))));
  } else g.hidden = true;

  $("verdict-tune").hidden = !(ok && v.tune_warning); $("verdict-tune").textContent = v.tune_warning ? `${v.tune_warning} You can continue, or try again.` : "";
  $("speech-box").hidden = !v.speech_detected;
  $("btn-continue").hidden = !ok;
  announce(title);
  (ok ? $("btn-continue") : $("btn-retake")).focus();
}

$("btn-retake").addEventListener("click", () => { resetTake(); setCaptureEnabled($("consent").checked); setStep(1); });

$("btn-speech").addEventListener("click", async () => {
  const btn = $("btn-speech"); btn.disabled = true; btn.textContent = "Making a preview…";
  try {
    const res = await post(`/api/sessions/${state.sid}/speech-preview`);
    const a = $("speech-audio"); a.src = res.wav_url; a.hidden = false;
  } catch (err) { banner(err.message); }
  btn.disabled = false; btn.textContent = "Make a preview";
});

$("btn-continue").addEventListener("click", async () => {
  const btn = $("btn-continue"); btn.disabled = true;
  try {
    const q = await api(`/api/sessions/${state.sid}/questions?strategy=eig&k=3`);
    state.questions = q.questions || [];
    state.duration = state.verdict.duration_s || 0;
    setStep(3);
    buildTuneStep();
  } catch (err) { banner(err.message); }
  btn.disabled = false;
});

/* ----------------------------------------------- step 3: ribbon + player */

const RB = { W: 900, H: 250, padL: 46, padR: 14, laneTop: 22, laneBot: 176, waveMid: 214, waveAmp: 22 };
const svgNS = "http://www.w3.org/2000/svg";
const s = (tag, attrs = {}, text) => {
  const el = document.createElementNS(svgNS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text != null) el.textContent = text;
  return el;
};

function buildRibbon() {
  const v = state.verdict;
  // Draw at the real on-screen width so text stays readable on phones.
  RB.W = Math.max(320, Math.min(900, Math.round($("ribbon").clientWidth || 860)));
  RB.H = RB.W < 560 ? 230 : 250;
  RB.laneBot = RB.H - 74;
  RB.waveMid = RB.H - 36;
  RB.padL = RB.W < 560 ? 40 : 46;
  const dur = Math.max(1, v.duration_s || 1);
  const pt = v.pitch_track || { t_s: [], f0_hz: [], voiced: [] };
  const x = (t) => RB.padL + (t / dur) * (RB.W - RB.padL - RB.padR);

  const midi = [];
  pt.f0_hz.forEach((f, i) => { if (pt.voiced[i] && f > 0) midi.push(69 + 12 * Math.log2(f / 440)); });
  let lo = midi.length ? Math.min(...midi) - 1.5 : 55;
  let hi = midi.length ? Math.max(...midi) + 1.5 : 72;
  if (hi - lo < 12) { const c = (hi + lo) / 2; lo = c - 6; hi = c + 6; }
  const y = (m) => RB.laneBot - ((m - lo) / (hi - lo)) * (RB.laneBot - RB.laneTop);

  const svg = s("svg", { viewBox: `0 0 ${RB.W} ${RB.H}`, "aria-hidden": "true", focusable: "false" });

  // note grid (natural notes); a label is skipped when it would touch the one below it
  let lastLabelY = Infinity;
  for (let m = Math.ceil(lo); m <= Math.floor(hi); m++) {
    const pc = ((m % 12) + 12) % 12;
    if ([1, 3, 6, 8, 10].includes(pc)) continue;
    const yy = y(m);
    svg.append(s("line", { x1: RB.padL, x2: RB.W - RB.padR, y1: yy, y2: yy, class: pc === 0 ? "rb-grid rb-grid-c" : "rb-grid" }));
    if (lastLabelY - yy >= 14 || pc === 0) {
      svg.append(s("text", { x: RB.padL - 6, y: yy + 4, class: "rb-label", "text-anchor": "end" }, noteName(m)));
      lastLabelY = yy;
    }
  }
  // time axis
  const step = dur <= 8 ? 1 : dur <= 20 ? 2 : 5;
  for (let t = 0; t <= dur + 1e-6; t += step) {
    svg.append(s("text", { x: x(t), y: RB.H - 6, class: "rb-label", "text-anchor": t === 0 ? "start" : "middle" }, `${t}s`));
  }
  // waveform lane
  (v.waveform || []).forEach((b, i, arr) => {
    const xx = RB.padL + (i / arr.length) * (RB.W - RB.padL - RB.padR);
    const w = (RB.W - RB.padL - RB.padR) / arr.length;
    const y1 = RB.waveMid - Math.max(0.6, Math.abs(b.max) * RB.waveAmp);
    const y2 = RB.waveMid + Math.max(0.6, Math.abs(b.min) * RB.waveAmp);
    svg.append(s("rect", { x: xx, y: y1, width: Math.max(0.8, w - 0.4), height: y2 - y1, class: "rb-wave" }));
  });
  // flagged moments
  state.questions.forEach((q, i) => {
    const x0 = x(q.start_s), x1 = x(q.end_s);
    svg.append(s("rect", { x: x0, y: RB.laneTop - 8, width: Math.max(6, x1 - x0), height: RB.laneBot - RB.laneTop + 16, class: "rb-flag" }));
    const cx = (x0 + x1) / 2;
    svg.append(s("circle", { cx, cy: 11, r: 9, class: "rb-badge" }));
    svg.append(s("text", { x: cx, y: 15, class: "rb-badge-text", "text-anchor": "middle" }, String(i + 1)));
  });
  // pitch line (decimated)
  let d = "", pen = false;
  const stride = Math.max(1, Math.floor(pt.t_s.length / 450));
  for (let i = 0; i < pt.t_s.length; i += stride) {
    if (pt.voiced[i] && pt.f0_hz[i] > 0) {
      const m = 69 + 12 * Math.log2(pt.f0_hz[i] / 440);
      d += `${pen ? "L" : "M"}${x(pt.t_s[i]).toFixed(1)} ${y(m).toFixed(1)} `;
      pen = true;
    } else pen = false;
  }
  svg.append(s("path", { d, class: "rb-line" }));
  svg.append(s("line", { id: "playhead", x1: RB.padL, x2: RB.padL, y1: 4, y2: RB.waveMid + RB.waveAmp, class: "rb-playhead" }));

  $("ribbon").replaceChildren(svg);
  const flagged = state.questions.map((q, i) => `moment ${i + 1} at ${q.start_s.toFixed(1)} seconds`).join(", ");
  $("ribbon-desc").textContent = `Pitch line of your ${dur.toFixed(1)} second recording.` + (flagged ? ` Flagged: ${flagged}.` : " No moments were flagged.");
}

function buildTuneStep() {
  const v = state.verdict;
  $("player").removeAttribute("src");
  document.querySelector('input[name="src"][value="original"]').checked = true;
  setPlayerSource("original", false);
  buildRibbon();
  $("cards").hidden = true; $("review").hidden = true; $("ask").hidden = false;
  $("btn-yes").disabled = false; $("btn-notquite").disabled = false;
  const none = $("nothing-unclear");
  if (state.questions.length === 0) {
    none.hidden = false; none.className = "note";
    none.textContent = "Nothing looked unclear to us, so there is nothing to ask. If it still does not sound like your tune, record another take.";
  } else none.hidden = true;
  $("play-time").textContent = `0:00 / ${fmtTime(v.duration_s)}`;
}

const player = $("player");
function srcUrl(which) {
  const u = state.verdict.audio_urls;
  return which === "heard" ? u.heard_after : u.original;
}
function setPlayerSource(which, keepPlaying = true) {
  const wasPlaying = !player.paused;
  const t = player.currentTime || 0;
  player.src = srcUrl(which);
  player.addEventListener("loadedmetadata", () => {
    try { player.currentTime = Math.min(t, player.duration || t); } catch (_) {}
    if (keepPlaying && wasPlaying) player.play().catch(() => {});
  }, { once: true });
  updatePlayUi();
}
document.querySelectorAll('input[name="src"]').forEach((r) => r.addEventListener("change", (e) => setPlayerSource(e.target.value)));

function playerDuration() { return Number.isFinite(player.duration) && player.duration > 0 ? player.duration : state.duration || 1; }

function updatePlayUi() {
  const playing = !player.paused;
  const b = $("btn-play");
  b.textContent = playing ? "❚❚" : "▶";
  b.setAttribute("aria-label", playing ? "Pause" : "Play");
  const dur = playerDuration();
  $("scrub").value = String(Math.round((player.currentTime / dur) * 1000));
  $("play-time").textContent = `${fmtTime(player.currentTime)} / ${fmtTime(dur)}`;
  const ph = $("playhead");
  if (ph) {
    const xx = RB.padL + (player.currentTime / Math.max(1, state.verdict.duration_s || dur)) * (RB.W - RB.padL - RB.padR);
    ph.setAttribute("x1", xx); ph.setAttribute("x2", xx);
  }
}
let raf = null;
function loop() { updatePlayUi(); if (!player.paused) raf = requestAnimationFrame(loop); }
player.addEventListener("play", () => { $("clip-audio").pause(); resetChips(); cancelAnimationFrame(raf); raf = requestAnimationFrame(loop); updatePlayUi(); });
["pause", "ended", "seeked", "timeupdate"].forEach((ev) => player.addEventListener(ev, updatePlayUi));
$("btn-play").addEventListener("click", () => { player.paused ? player.play().catch(() => banner("Your browser blocked playback. Press play again.")) : player.pause(); });
$("scrub").addEventListener("input", (e) => { player.currentTime = (Number(e.target.value) / 1000) * playerDuration(); updatePlayUi(); });
$("ribbon").addEventListener("click", (e) => {
  const svg = $("ribbon").querySelector("svg");
  if (!svg) return;
  const r = svg.getBoundingClientRect();
  const xv = ((e.clientX - r.left) / r.width) * RB.W;
  const frac = Math.min(1, Math.max(0, (xv - RB.padL) / (RB.W - RB.padL - RB.padR)));
  player.currentTime = frac * Math.max(1, state.verdict.duration_s || playerDuration());
  updatePlayUi();
});

let resizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { if (state.step === 3 && state.verdict && state.verdict.pitch_track) { buildRibbon(); updatePlayUi(); } }, 150);
});

/* ---- yes / not quite */

$("btn-yes").addEventListener("click", async () => {
  $("btn-yes").disabled = true;
  try {
    await post(`/api/sessions/${state.sid}/answers`, { confirmed_as_heard: true, answers: [] });
    await toReady();
  } catch (err) { banner(err.message); $("btn-yes").disabled = false; }
});

$("btn-notquite").addEventListener("click", () => {
  if (!state.questions.length) {
    const none = $("nothing-unclear");
    none.hidden = false;
    none.replaceChildren(
      h("p", { text: "We found no moment to ask about. A clearer, steadier take usually helps most." }),
      h("button", { class: "btn btn-secondary", type: "button", onclick: () => { resetTake(); setCaptureEnabled($("consent").checked); setStep(1); } }, "Record another take"),
    );
    return;
  }
  player.pause();
  state.qi = 0; state.answers = [];
  $("ask").hidden = true; $("cards").hidden = false;
  renderCard();
  $("card-heading").focus();
});

/* ---- question cards */

function describe(q) {
  const t = q.boundary_s != null ? q.boundary_s : (q.start_s + q.end_s) / 2;
  const when = `Around ${t.toFixed(1)} seconds`;
  if (q.factor === "boundary") {
    return { question: `${when}: did you sing one held note, or two separate notes?` };
  }
  const dev = Number(q.deviation_cents || 0);
  return { question: `${when}: the pitch is a little ${dev < 0 ? "flat" : "sharp"}. Did you mean it that way?` };
}
function optionLabel(q, opt) {
  switch (opt.action) {
    case "merge": return "One held note";
    case "split": return "Two separate notes";
    case "preserve": return "Yes, leave it as I sang it";
    case "centre": {
      const c = Math.abs(Number(q.recommended_shift_cents || 0));
      const semis = c / 100;
      return `No, nudge it toward the nearest note (a small change, about ${semis.toFixed(1)} of a semitone)`;
    }
    default: return opt.label;
  }
}

const clip = $("clip-audio");
function resetChips() { document.querySelectorAll(".chip[aria-pressed='true']").forEach((c) => { c.setAttribute("aria-pressed", "false"); c.firstChild.textContent = "▶ "; }); }
function chip(label, url) {
  const b = h("button", { class: "chip", type: "button", "aria-pressed": "false" }, h("span", { "aria-hidden": "true", text: "▶ " }), label);
  b.addEventListener("click", () => {
    const wasOn = b.getAttribute("aria-pressed") === "true";
    player.pause(); clip.pause(); resetChips();
    if (wasOn) return;
    clip.src = url;
    clip.play().then(() => { b.setAttribute("aria-pressed", "true"); b.firstChild.textContent = "❚❚ "; }).catch(() => banner("Your browser blocked playback. Press play again."));
  });
  return b;
}
clip.addEventListener("ended", resetChips);
clip.addEventListener("pause", () => { if (clip.ended || clip.currentTime === 0) resetChips(); });

function renderCard() {
  const q = state.questions[state.qi];
  const n = state.questions.length;
  $("card-progress").textContent = `Question ${state.qi + 1} of ${n}`;
  const d = describe(q);
  $("card-body").replaceChildren(
    h("p", { class: "card-q", text: d.question }),
    h("div", { class: "chips" }, chip("Your recording", q.clips.orig_url)),
    h("div", { class: "options" },
      h("div", { class: "option" },
        h("strong", { text: `1 · ${optionLabel(q, q.option_a)}` }),
        chip("Hear option 1", q.clips.opt_a_url),
        h("button", { class: "btn btn-primary", type: "button", "data-choice": "optA" }, "Choose 1")),
      h("div", { class: "option" },
        h("strong", { text: `2 · ${optionLabel(q, q.option_b)}` }),
        chip("Hear option 2", q.clips.opt_b_url),
        h("button", { class: "btn btn-primary", type: "button", "data-choice": "optB" }, "Choose 2"))),
    h("div", { class: "actions" },
      h("button", { class: "btn btn-secondary", type: "button", "data-choice": "skip" }, "I can’t tell")),
  );
  $("card-body").querySelectorAll("[data-choice]").forEach((b) => b.addEventListener("click", () => answer(b.dataset.choice)));
  announce(`Question ${state.qi + 1} of ${n}. ${d.question}`);
}

let answering = false;
async function answer(choice) {
  if (answering || $("cards").hidden) return;
  answering = true;
  clip.pause(); resetChips();
  const q = state.questions[state.qi];
  state.answers.push({ qid: q.qid, choice });
  state.qi += 1;
  try {
    if (state.qi < state.questions.length) { renderCard(); $("card-heading").focus(); return; }
    const res = await post(`/api/sessions/${state.sid}/answers`, { confirmed_as_heard: false, answers: state.answers });
    state.centredIds = res.centred_span_ids || [];
    if (res.needs_repair_review) await showReview(); else await toReady();
  } catch (err) {
    banner(err.message);
    state.qi = Math.max(0, state.qi - 1); state.answers.pop();
    if (!$("cards").hidden && state.qi < state.questions.length) renderCard();
  } finally { answering = false; }
}

document.addEventListener("keydown", (e) => {
  if (state.step !== 3 || $("cards").hidden || e.ctrlKey || e.metaKey || e.altKey) return;
  const tag = (e.target && e.target.tagName) || "";
  if (["INPUT", "SELECT", "TEXTAREA"].includes(tag)) return;
  const k = e.key.toLowerCase();
  if (k === "1") answer("optA"); else if (k === "2") answer("optB"); else if (k === "s") answer("skip");
});

/* ---- review of nudges */

async function showReview() {
  const rep = await post(`/api/sessions/${state.sid}/repair`, { approved_span_ids: state.centredIds });
  state.edits = rep.edits || [];
  $("cards").hidden = true; $("review").hidden = false;
  const list = $("review-list");
  const anyOk = state.edits.some((e) => e.verified);
  if (!state.edits.length) {
    list.replaceChildren(h("p", { class: "note", text: "No change was made. Your recording is kept exactly as you sang it." }));
  } else {
    list.replaceChildren(...state.edits.map((ed) => {
      const where = `${ed.note_name}, ${ed.start_s.toFixed(1)} to ${ed.end_s.toFixed(1)} seconds`;
      if (!ed.verified) {
        return h("div", { class: "edit-card" },
          h("strong", { text: where }),
          h("p", { class: "small muted", text: "We tried this change, but the re-check did not confirm that it helped, so it was undone. Your original is kept for this moment." }));
      }
      return h("div", { class: "edit-card" },
        h("strong", { text: where }),
        h("p", { class: "small muted", text: `Nudged by about ${Math.abs(ed.applied_shift_cents).toFixed(0)} cents. The re-check puts it ${Math.abs(ed.after_deviation_cents ?? 0).toFixed(0)} cents from the note, down from ${Math.abs(ed.before_deviation_cents).toFixed(0)}.` }),
        h("div", { class: "chips" }, chip("Before", ed.before_url), chip("After", ed.after_url)),
        h("label", { class: "keep" }, h("input", { type: "checkbox", checked: true, "data-span": String(ed.span_id) }), "Keep this change"));
    }));
  }
  $("btn-apply").textContent = anyOk ? "Apply my choices and finish" : "Continue";
  announce("Review the change");
  $("review-heading").focus();
}

$("btn-apply").addEventListener("click", async () => {
  const keep = [...document.querySelectorAll("#review-list input[type=checkbox]")].filter((c) => c.checked).map((c) => Number(c.dataset.span));
  $("btn-apply").disabled = true;
  try {
    await post(`/api/sessions/${state.sid}/repair`, { approved_span_ids: keep });
    await toReady();
  } catch (err) { banner(err.message); }
  $("btn-apply").disabled = false;
});

/* ----------------------------------------------------------- step 4: ready */

async function toReady() {
  state.context = await api(`/api/sessions/${state.sid}/context`);
  const q = state.context.key_question;
  if (q.needed && !q.answered) { showKeyQuestion(q.reason); return; }
  await finishReady();
}

function showKeyQuestion(reason) {
  player.pause(); clip.pause(); $("final-audio").pause(); $("chords-audio").pause();
  const c = state.context;
  if (!c.key_clips) { banner("This take is too short to compare two endings."); return; }
  $("step-3").hidden = true; $("step-4").hidden = true; $("step-key").hidden = false;
  $("key-lead").textContent = {
    conflict: "Your tune does not seem to fit the home chord you heard before singing. Both clips play your tune between two chords. Pick the one where the end feels like home.",
    unsure: "We are not sure where your tune feels at home. Both clips play your tune between two chords. Pick the one where the end feels like home.",
  }[reason] || "Both clips play your tune between two chords. Pick the one where the end feels like home.";
  $("key-chip-a").replaceChildren(chip("Hear option 1", c.key_clips.optA));
  $("key-chip-b").replaceChildren(chip("Hear option 2", c.key_clips.optB));
  $("h-key").focus({ preventScroll: true }); window.scrollTo({ top: 0 });
  announce("Which one sounds finished?");
}
document.querySelectorAll("[data-key]").forEach((b) => b.addEventListener("click", async () => {
  clip.pause(); resetChips(); clearBanner();
  try {
    state.context = await post(`/api/sessions/${state.sid}/context`, { key_choice: b.dataset.key });
    $("step-key").hidden = true;
    await finishReady();
  } catch (err) { $("step-key").hidden = false; banner(err.message); }
}));

const FROM = { captured: "set before you sang", user: "you told us", estimated: "our guess", unknown: "not known" };
function renderContext(c) {
  const row = (name, f, show) => [h("dt", { text: name }), h("dd", { text: f.value == null ? "Not known" : `${show(f.value)} (${FROM[f.source]})` })];
  $("context-kv").replaceChildren(
    ...row("Home note", c.tonic_pc, (v) => `${NOTE_NAMES[v]} ${c.mode.value}`),
    ...row("Speed", c.tempo_bpm, (v) => `${Math.round(v)} beats a minute`),
    ...row("First beat", c.first_beat_s, (v) => `${v.toFixed(2)} s`),
    ...row("Length", c.bars_available, (v) => `${v} bar${v === 1 ? "" : "s"}`),
    ...row("Style", c.genre, (v) => v[0].toUpperCase() + v.slice(1)));
  $("btn-change-key").hidden = !c.key_clips;
  const miss = c.missing_for_chords;
  $("tune-warning").hidden = !c.tune_warning; $("tune-warning").textContent = c.tune_warning || "";
  $("btn-chords").disabled = miss.length > 0;
  $("chords-note").textContent = miss.some((m) => m === "tempo_bpm" || m === "first_beat_s")
    ? "We do not know the beat of this recording yet. Press “Tap the beat”, or record with a count-in."
    : miss.length ? "We could not find a home note in this recording." : `The team’s chord models will suggest chords for this tune.${c.bars_available.value < 8 ? " It is shorter than 8 bars, so it is repeated for them." : ""}${c.tempo_bpm.source === "estimated" ? " We guessed your beat. If the chords change at the wrong moment, press “Tap the beat”." : ""}${c.tonic_pc.source === "estimated" ? " Your home note is only our guess. If the chords sound wrong, press “Check my home note”." : ""}`;
}

function renderChords(r) {
  $("chords-audio").hidden = !r; $("chord-line").hidden = !r;
  if (!r) { $("chords-audio").pause(); $("chords-audio").removeAttribute("src"); return; }
  $("chords-audio").src = `${r.audio_url}?v=${Date.now()}`;
  const seq = r.chords.map((c) => c.label).filter((l, i, a) => l !== a[i - 1]);
  const nice = (l) => l === "N" ? "no chord" : l.replace(":maj7", "maj7").replace(":min7", "m7").replace(":maj", "").replace(":min", "m").replace(":", "");
  $("chord-line").textContent = `Chords: ${seq.map(nice).join(" · ")}`;
}

$("btn-change-key").addEventListener("click", () => showKeyQuestion(null));
$("btn-chords").addEventListener("click", makeChords);
async function makeChords() {
  const b = $("btn-chords"); b.disabled = true; b.textContent = "Making chords…"; clearBanner(); $("final-audio").pause();
  const run = state.run;
  try {
    const made = await post(`/api/sessions/${state.sid}/chords`);
    if (run !== state.run) { b.textContent = "Make chords again"; return; }                 // a new take was started meanwhile
    renderChords(made); announce("Your chords are ready"); $("chords-audio").focus({ preventScroll: true }); await refreshReceipt();
  } catch (err) { if (run === state.run) banner(err.message); }
  b.disabled = false; b.textContent = "Make chords again";
}

/* ---- tap the beat: times come from the audio element, so they are on the recording's own clock */
let taps = [];
const tapAudio = $("tap-audio");
function tapReset() { taps = []; tapAudio.pause(); $("btn-tap").textContent = "Start"; $("btn-tap-done").disabled = true; $("tap-count").textContent = ""; }
$("btn-tap-open").addEventListener("click", () => { const box = $("tap-box"); box.hidden = !box.hidden; tapReset(); if (!box.hidden) { tapAudio.src = $("final-audio").src; $("btn-tap").focus(); } });
$("btn-tap").addEventListener("pointerdown", (e) => { e.preventDefault(); $("btn-tap").focus(); tapOnce(); });
$("btn-tap").addEventListener("keydown", (e) => { if ((e.key === " " || e.key === "Enter") && !e.repeat) { e.preventDefault(); tapOnce(); } });
$("btn-tap").addEventListener("keyup", (e) => { if (e.key === " ") e.preventDefault(); });      // no second tap on release
$("btn-tap").addEventListener("click", (e) => { if (e.detail === 0) tapOnce(); });      // screen readers send a click only
function tapOnce() {
  if (tapAudio.paused) {
    tapReset(); $("final-audio").pause(); $("chords-audio").pause(); tapAudio.currentTime = 0;
    tapAudio.play().then(() => { $("btn-tap").textContent = "Tap"; }).catch(() => banner("Your browser blocked playback. Press start again."));
    return;
  }
  taps.push(tapAudio.currentTime);
  $("tap-count").textContent = `${taps.length} tap${taps.length === 1 ? "" : "s"}`;
  $("btn-tap-done").disabled = taps.length < 8;
}
tapAudio.addEventListener("ended", () => { $("btn-tap").textContent = "Start again"; });
$("btn-tap-done").addEventListener("click", async () => {
  clearBanner(); tapAudio.pause();
  try {
    state.context = await post(`/api/sessions/${state.sid}/context`, { taps_s: taps });
    $("tap-box").hidden = true; renderContext(state.context); renderChords(null); announce("Your beat is saved"); await makeChords();
  } catch (err) { tapReset(); banner(err.message); }
});

async function refreshReceipt() { renderReceipt(await api(`/api/sessions/${state.sid}/handoff`)); }

async function finishReady() {
  const hf = await api(`/api/sessions/${state.sid}/handoff`);
  renderReady(hf);
  setStep(4);
  if (!hf.chords && !state.context.missing_for_chords.length) await makeChords();
}

function renderReady(hf) {
  const ua = hf.user_answers || {};
  const asked = (ua.answers || []).length;
  const skipped = (ua.answers || []).filter((a) => a.choice === "skip").length;
  const applied = (hf.repairs && hf.repairs.applied_count) || 0;
  const points = [];
  if (hf.status === "ACCEPT_UNCHANGED") points.push("Your recording was kept as you sang it.");
  else if (applied > 0) points.push(`${applied} moment${applied > 1 ? "s were" : " was"} nudged toward the note, as you chose.`);
  else points.push("Your recording was lightly cleaned up.");
  if (ua.confirmed_as_heard) points.push("You confirmed that it sounds like your tune.");
  else if (asked) {
    points.push(`You answered ${asked - skipped} of ${asked} question${asked > 1 ? "s" : ""}${skipped ? ` and skipped ${skipped}` : ""}.`);
    if (asked - skipped > 0) points.push("Your answers are saved with the recording as hints for the next stage.");
  }
  $("ready-lead").textContent = "Your take passed the checks and is ready to be turned into harmony.";
  $("ready-points").replaceChildren(...points.map((p) => h("li", { text: p })));
  $("final-audio").src = hf.accepted_audio_url;
  state.context = hf.musical_context;
  if (hf.musical_context) renderContext(hf.musical_context);
  renderChords(hf.chords);
  renderReceipt(hf);
}

function renderReceipt(hf) {
  const ua = hf.user_answers || {};

  const kv = [
    ["Status", hf.status], ["Schema", hf.schema], ["Session", `${state.sid.slice(0, 8)}…`],
    ["Checked in", hf.processing_elapsed_s != null ? `${hf.processing_elapsed_s} s` : "n/a"],
    ["accepted.wav SHA-256", hf.accepted_sha256 || "none"],
    ["Question policy", ((ua.policy_hash || "").slice(0, 16) || "n/a") + (ua.strategy ? ` (${ua.strategy})` : "") + (ua.product_filter ? ` + ${ua.product_filter}` : "")],
    ["Policy note", "the simulated evaluation used the unfiltered question set"],
    ["Trust values", "hand-set heuristic, not calibrated"],
  ];
  $("receipt-kv").replaceChildren(...kv.flatMap(([k, v]) => [h("dt", { text: k }), h("dd", { text: v })]));

  const spans = (hf.intent_map && hf.intent_map.spans) || [];
  const th = ["Span", "Time", "Note", "State", "Edit", "p(split)", "p(inflection)", "Trust"];
  $("intent-table").replaceChildren(
    h("thead", {}, h("tr", {}, th.map((x) => h("th", { text: x })))),
    h("tbody", {}, spans.map((sp) => h("tr", {},
      h("td", { text: `#${sp.span_id}` }), h("td", { text: `${sp.t0}–${sp.t1} s` }), h("td", { text: sp.note_name }),
      h("td", { text: sp.state }), h("td", { text: sp.edit_outcome || "" }),
      h("td", { text: sp.p_split }), h("td", { text: sp.p_inflection == null ? "n/a" : sp.p_inflection }), h("td", { text: sp.span_trust })))),
  );
  $("dl-audio").href = hf.accepted_audio_url || "#";
  $("dl-sidecar").href = hf.sidecar_url || "#";
  const slim = { ...hf, sidecar: "(see sidecar.json)" };
  $("receipt-json").textContent = JSON.stringify(slim, null, 2);
}

$("btn-another").addEventListener("click", () => { resetTake(); setCaptureEnabled($("consent").checked); setStep(1); });

/* ------------------------------------------------------------------ delete */

async function deleteRecording() {
  if (!state.sid) return;
  const sid = state.sid;
  try {
    await api(`/api/sessions/${sid}`, { method: "DELETE" });
  } catch (err) { banner(err.message); return; }
  state.sid = null; store(SESSION_KEY, null);
  $("btn-delete-header").hidden = true;
  resetTake(); setCaptureEnabled($("consent").checked); setStep(1);
  banner("Your recording and everything derived from it were deleted.", "ok");
}
$("btn-delete").addEventListener("click", deleteRecording);

let armed = null;
$("btn-delete-header").addEventListener("click", (e) => {
  const b = e.currentTarget;
  if (armed) { clearTimeout(armed); armed = null; b.textContent = "Delete my recording"; deleteRecording(); return; }
  b.textContent = "Press again to confirm";
  armed = setTimeout(() => { armed = null; b.textContent = "Delete my recording"; }, 4000);
});

/* -------------------------------------------------------------------- boot */

async function boot() {
  const consented = load(CONSENT_KEY) === "1";
  $("consent").checked = consented;
  setCaptureEnabled(consented);
  loadExamples();
  const sid = load(SESSION_KEY);
  if (!sid) return;
  // Resume: only if this session already finished; otherwise start clean.
  try {
    const hf = await api(`/api/sessions/${sid}/handoff`);
    const ua = hf.user_answers || {};
    const finished = ua.confirmed_as_heard || (ua.answers || []).length > 0;
    if (hf.accepted_audio_url && finished) {
      state.sid = sid;
      $("btn-delete-header").hidden = false;
      state.verdict = { duration_s: 0 };
      renderReady(hf);
      setStep(4, "h-4");
      return;
    }
  } catch (_) { /* expired or deleted */ }
  store(SESSION_KEY, null);
}
boot();
