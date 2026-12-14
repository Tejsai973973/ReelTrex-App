let currentMode = "local";
let activeJobId = null;
let pollTimer = null;
let countdownTimer = null;
let resetTimer = null;
let expiresAtMs = null;
let resetAtMs = null;
let defaultLinks = [];
let deferredInstallPrompt = null;

const AUTO_RESET_SECONDS = 30;

const SAMPLE_DEMO = {
  totalDuration: 59.6,
  stats: [
    ["Input", "240.0s"],
    ["Reel", "59.6s"],
    ["Budget", "60.0s"],
    ["Ratio", "4.03x"],
    ["Clips", "3"],
  ],
  segments: [
    {
      source_timecode: "00:01:12.400",
      reel_start: 0.0,
      reel_end: 19.2,
      score: 0.812,
      text_score: 0.854,
      visual_score: 0.644,
      transcript: "Markets opened higher as earnings estimates beat forecasts across key sectors.",
    },
    {
      source_timecode: "00:02:48.100",
      reel_start: 19.2,
      reel_end: 41.0,
      score: 0.779,
      text_score: 0.821,
      visual_score: 0.611,
      transcript: "Policy shifts and tax proposals remain central to small business hiring plans.",
    },
    {
      source_timecode: "00:04:15.500",
      reel_start: 41.0,
      reel_end: 59.6,
      score: 0.746,
      text_score: 0.775,
      visual_score: 0.630,
      transcript: "Analysts point out where consumer spending is holding steady and where margins tighten.",
    },
  ],
};

const pages = {
  home: document.getElementById("page-home"),
  demo: document.getElementById("page-demo"),
  studio: document.getElementById("page-studio"),
};
const pageHistory = ["home"];

const modeBtns = document.querySelectorAll(".seg-btn");
const panelLocal = document.getElementById("panel-local");
const panelArchive = document.getElementById("panel-archive");
const videoFilesEl = document.getElementById("video-files");
const captionsFileEl = document.getElementById("captions-file");
const selectedFilesList = document.getElementById("selected-files-list");
const archiveLinksEl = document.getElementById("archive-links");
const loadExampleBtn = document.getElementById("load-example");
const visualWeightEl = document.getElementById("visual-weight");
const visualWeightLabel = document.getElementById("visual-weight-label");
const form = document.getElementById("reel-form");
const submitBtn = document.getElementById("submit-btn");
const livePill = document.getElementById("live-pill");
const statusText = document.getElementById("status-text");
const errorBox = document.getElementById("error-box");
const infoBox = document.getElementById("info-box");
const progressBox = document.getElementById("progress-box");
const progressStage = document.getElementById("progress-stage");
const progressPct = document.getElementById("progress-pct");
const progressFill = document.getElementById("progress-fill");
const emptyState = document.getElementById("empty-state");
const resultsSection = document.getElementById("results");
const timerBanner = document.getElementById("timer-banner");
const timerText = document.getElementById("timer-text");
const countdownLabel = document.getElementById("countdown-label");
const expiredPanel = document.getElementById("expired-panel");
const resetCountdownLabel = document.getElementById("reset-countdown-label");
const newReelBtn = document.getElementById("new-reel-btn");
const player = document.getElementById("reel-player");
const segmentsBody = document.getElementById("segments-body");
const purgeBtn = document.getElementById("purge-btn");
const dlReel = document.getElementById("dl-reel");
const dlSrt = document.getElementById("dl-srt");
const dlJson = document.getElementById("dl-json");
const dlInput = document.getElementById("dl-input");
const installAppBtn = document.getElementById("install-app-btn");
const installHelp = document.getElementById("install-help");

if (window.matchMedia("(display-mode: standalone)").matches || window.navigator.standalone === true) {
  installAppBtn.classList.add("is-hidden");
}

window.addEventListener("beforeinstallprompt", (event) => {
  event.preventDefault();
  deferredInstallPrompt = event;
  installAppBtn.classList.remove("is-hidden");
});

window.addEventListener("appinstalled", () => {
  deferredInstallPrompt = null;
  installAppBtn.classList.add("is-hidden");
  installHelp.classList.add("is-hidden");
});

installAppBtn.addEventListener("click", async () => {
  if (deferredInstallPrompt) {
    deferredInstallPrompt.prompt();
    await deferredInstallPrompt.userChoice;
    deferredInstallPrompt = null;
    installHelp.classList.add("is-hidden");
    return;
  }

  const ua = navigator.userAgent || "";
  const isIOS = /iPad|iPhone|iPod/.test(ua);
  const message = isIOS
    ? "To install ReelTrex on iPhone or iPad, open the Share menu and tap Add to Home Screen."
    : "To install ReelTrex, use your browser menu (Install ReelTrex / Add to Home Screen / Add to Dock).";
  installHelp.textContent = message;
  installHelp.classList.toggle("is-hidden");
});

if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  });
}

function renderPage(pageName) {
  Object.entries(pages).forEach(([key, el]) => {
    el.classList.toggle("active", key === pageName);
  });
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function goToPage(pageName) {
  if (!pages[pageName]) return;
  if (pageHistory[pageHistory.length - 1] !== pageName) {
    pageHistory.push(pageName);
  }
  renderPage(pageName);
}

function goBack() {
  if (pageHistory.length > 1) {
    pageHistory.pop();
  }
  renderPage(pageHistory[pageHistory.length - 1]);
}

document.querySelectorAll("[data-goto]").forEach((btn) => {
  btn.addEventListener("click", () => goToPage(btn.dataset.goto));
});

document.querySelectorAll("[data-back]").forEach((btn) => {
  btn.addEventListener("click", goBack);
});

document.getElementById("home-logo").addEventListener("click", (e) => {
  e.preventDefault();
  goToPage("home");
});

function setPillState(state, text) {
  livePill.classList.remove("is-busy", "is-error");
  if (state === "busy") livePill.classList.add("is-busy");
  if (state === "error") livePill.classList.add("is-error");
  statusText.textContent = text;
}

function setProgress(pct, stage) {
  const clamped = Math.max(0, Math.min(100, Number(pct || 0)));
  progressBox.classList.remove("is-hidden");
  progressFill.style.width = `${clamped}%`;
  progressPct.textContent = `${clamped}%`;
  if (stage) progressStage.textContent = stage;
}

function hideProgress() {
  progressBox.classList.add("is-hidden");
}

function showError(message) {
  hideProgress();
  errorBox.textContent = message;
  errorBox.classList.remove("is-hidden");
  setPillState("error", "Error");
}

function clearError() {
  errorBox.textContent = "";
  errorBox.classList.add("is-hidden");
}

function showInfo(message) {
  infoBox.textContent = message;
  infoBox.classList.remove("is-hidden");
}

function clearInfo() {
  infoBox.textContent = "";
  infoBox.classList.add("is-hidden");
}

function formatSeconds(sec) {
  const value = Number(sec || 0);
  const mins = Math.floor(value / 60);
  const rem = (value % 60).toFixed(1).padStart(4, "0");
  return `${mins}:${rem}`;
}

function clearAllTimers() {
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
  if (countdownTimer) {
    clearInterval(countdownTimer);
    countdownTimer = null;
  }
  if (resetTimer) {
    clearInterval(resetTimer);
    resetTimer = null;
  }
}

function resetStudioToDefault() {
  clearAllTimers();
  activeJobId = null;

  form.reset();
  currentMode = "local";
  modeBtns.forEach((item) => item.classList.toggle("active", item.dataset.mode === "local"));
  panelLocal.classList.remove("is-hidden");
  panelArchive.classList.add("is-hidden");
  selectedFilesList.innerHTML = "";
  videoFilesEl.value = "";
  captionsFileEl.value = "";
  visualWeightEl.value = "0.20";
  visualWeightLabel.textContent = "0.20";
  submitBtn.disabled = false;

  player.pause();
  player.removeAttribute("src");
  while (player.firstChild) {
    player.removeChild(player.firstChild);
  }
  player.load();

  segmentsBody.innerHTML = "";
  expiredPanel.classList.add("is-hidden");
  timerBanner.classList.remove("is-expired");
  timerText.textContent = "Server auto-delete timer:";
  countdownLabel.textContent = "01:00";
  resultsSection.classList.add("is-hidden");
  hideProgress();
  clearError();
  clearInfo();
  emptyState.classList.remove("is-hidden");
  setPillState("ready", "Ready");
}

function startResetCountdown() {
  if (resetTimer) {
    clearInterval(resetTimer);
    resetTimer = null;
  }
  expiredPanel.classList.remove("is-hidden");
  resetAtMs = Date.now() + AUTO_RESET_SECONDS * 1000;

  function tick() {
    const remainingSec = Math.max(0, Math.ceil((resetAtMs - Date.now()) / 1000));
    const secs = String(remainingSec).padStart(2, "0");
    resetCountdownLabel.textContent = `00:${secs}`;
    if (remainingSec <= 0) {
      resetStudioToDefault();
    }
  }

  tick();
  resetTimer = setInterval(tick, 500);
}

function markFilesExpired() {
  if (countdownTimer) {
    clearInterval(countdownTimer);
    countdownTimer = null;
  }
  timerBanner.classList.add("is-expired");
  timerText.textContent = "Server auto-delete timer:";
  countdownLabel.textContent = "Deleted";
  [dlReel, dlSrt, dlJson, dlInput].forEach((el) => {
    el.removeAttribute("href");
    el.setAttribute("aria-disabled", "true");
    el.style.pointerEvents = "none";
    el.style.opacity = "0.45";
  });
  purgeBtn.disabled = true;
  setPillState("ready", "Server files deleted");
  startResetCountdown();
}

function enableDownloadLinks() {
  [dlReel, dlSrt, dlJson, dlInput].forEach((el) => {
    el.removeAttribute("aria-disabled");
    el.style.pointerEvents = "";
    el.style.opacity = "";
  });
  purgeBtn.disabled = false;
  timerBanner.classList.remove("is-expired");
  expiredPanel.classList.add("is-hidden");
}

function startCountdown(targetEpochSec) {
  if (countdownTimer) {
    clearInterval(countdownTimer);
    countdownTimer = null;
  }
  if (resetTimer) {
    clearInterval(resetTimer);
    resetTimer = null;
  }
  expiresAtMs = Number(targetEpochSec || 0) * 1000;

  function tick() {
    const remainingSec = Math.max(0, Math.ceil((expiresAtMs - Date.now()) / 1000));
    const mins = String(Math.floor(remainingSec / 60)).padStart(2, "0");
    const secs = String(remainingSec % 60).padStart(2, "0");
    countdownLabel.textContent = `${mins}:${secs}`;
    if (remainingSec <= 0) {
      markFilesExpired();
      showInfo("1-minute download window ended — server files for this job have been deleted.");
    }
  }

  tick();
  countdownTimer = setInterval(tick, 500);
}

newReelBtn.addEventListener("click", resetStudioToDefault);

function initDemoPage() {
  const metricsEl = document.getElementById("demo-metrics");
  metricsEl.innerHTML = "";
  for (const [label, val] of SAMPLE_DEMO.stats) {
    const chip = document.createElement("span");
    chip.className = "metric-chip";
    chip.innerHTML = `${label}:<strong>${val}</strong>`;
    metricsEl.appendChild(chip);
  }

  const trackEl = document.getElementById("demo-timeline-track");
  const demoBody = document.getElementById("demo-body");
  const activeInfo = document.getElementById("demo-active-info");
  const activeScore = document.getElementById("demo-active-score");

  trackEl.innerHTML = "";
  demoBody.innerHTML = "";

  const rowEls = [];
  const blockEls = [];

  function selectDemoSegment(idx) {
    const seg = SAMPLE_DEMO.segments[idx];
    rowEls.forEach((r, i) => r.classList.toggle("is-selected", i === idx));
    blockEls.forEach((b, i) => b.classList.toggle("is-selected", i === idx));
    activeInfo.textContent =
      `Moment #${idx + 1} (${formatSeconds(seg.reel_start)}–${formatSeconds(seg.reel_end)}) · "${seg.transcript}"`;
    activeScore.textContent = `Score ${seg.score.toFixed(3)} · Source ${seg.source_timecode}`;
  }

  SAMPLE_DEMO.segments.forEach((seg, idx) => {
    const spanSec = Math.max(2, seg.reel_end - seg.reel_start);
    const blockBtn = document.createElement("button");
    blockBtn.type = "button";
    blockBtn.className = "timeline-seg";
    blockBtn.style.flex = `${spanSec} 1 0`;
    blockBtn.textContent = `#${idx + 1} (${spanSec.toFixed(1)}s)`;
    blockBtn.addEventListener("click", () => selectDemoSegment(idx));
    trackEl.appendChild(blockBtn);
    blockEls.push(blockBtn);

    const tr = document.createElement("tr");
    tr.addEventListener("click", () => selectDemoSegment(idx));

    const cells = [
      [String(idx + 1), "mono-sm"],
      [seg.source_timecode, "mono-sm"],
      [`${formatSeconds(seg.reel_start)}–${formatSeconds(seg.reel_end)}`, "mono-sm"],
      [seg.score.toFixed(3), "mono-sm"],
      [seg.text_score.toFixed(3), "mono-sm"],
      [seg.visual_score.toFixed(3), "mono-sm"],
      [seg.transcript, ""],
    ];

    for (const [text, cls] of cells) {
      const td = document.createElement("td");
      td.textContent = text;
      if (cls) td.className = cls;
      tr.appendChild(td);
    }
    demoBody.appendChild(tr);
    rowEls.push(tr);
  });
}

async function initDefaults() {
  try {
    const response = await fetch("/api/defaults");
    if (!response.ok) return;
    const data = await response.json();
    defaultLinks = Array.isArray(data.default_links) ? data.default_links : [];
  } catch (_) {
    defaultLinks = [];
  }
}

modeBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    currentMode = btn.dataset.mode;
    modeBtns.forEach((item) => item.classList.toggle("active", item === btn));
    panelLocal.classList.toggle("is-hidden", currentMode !== "local");
    panelArchive.classList.toggle("is-hidden", currentMode !== "archive");
  });
});

videoFilesEl.addEventListener("change", () => {
  selectedFilesList.innerHTML = "";
  Array.from(videoFilesEl.files || []).forEach((file) => {
    const chip = document.createElement("span");
    chip.className = "file-pill";
    chip.textContent = file.name;
    selectedFilesList.appendChild(chip);
  });
});

loadExampleBtn.addEventListener("click", () => {
  archiveLinksEl.value = defaultLinks.join("\n");
});

visualWeightEl.addEventListener("input", () => {
  visualWeightLabel.textContent = Number(visualWeightEl.value).toFixed(2);
});

purgeBtn.addEventListener("click", async () => {
  if (!activeJobId) return;
  try {
    const resp = await fetch(`/api/jobs/${activeJobId}`, { method: "DELETE" });
    if (!resp.ok) throw new Error("Could not clean up job storage.");
    markFilesExpired();
    showInfo("Server files for this job have been deleted.");
  } catch (err) {
    showError(err.message);
  }
});

function renderResults(job) {
  const manifest = job.manifest;
  const jobId = job.id;
  activeJobId = jobId;

  document.getElementById("run-title").textContent = job.run_name;
  document.getElementById("caption-source-note").textContent =
    `Captions: ${manifest.caption_source} · ${manifest.candidate_count} candidates evaluated`;

  enableDownloadLinks();
  dlReel.href = `/api/jobs/${jobId}/files/reel`;
  dlSrt.href = `/api/jobs/${jobId}/files/srt`;
  dlJson.href = `/api/jobs/${jobId}/files/json`;

  if (job.has_input) {
    dlInput.href = `/api/jobs/${jobId}/files/input`;
    dlInput.classList.remove("is-hidden");
  } else {
    dlInput.classList.add("is-hidden");
  }

  if (job.expires_at) {
    startCountdown(job.expires_at);
  }

  const metricsEl = document.getElementById("metrics");
  const stats = [
    ["Input", `${manifest.input_duration_seconds}s`],
    ["Reel", `${manifest.reel_duration_seconds}s`],
    ["Budget", `${manifest.budget_seconds}s`],
    ["Ratio", `${manifest.compression_ratio}x`],
    ["Clips", `${manifest.segments.length}`],
  ];
  metricsEl.innerHTML = "";
  for (const [label, value] of stats) {
    const chip = document.createElement("span");
    chip.className = "metric-chip";
    chip.innerHTML = `${label}:<strong>${value}</strong>`;
    metricsEl.appendChild(chip);
  }

  while (player.firstChild) {
    player.removeChild(player.firstChild);
  }
  player.src = `/api/jobs/${jobId}/files/reel`;
  const track = document.createElement("track");
  track.kind = "subtitles";
  track.label = "English";
  track.srclang = "en";
  track.default = true;
  track.src = `/api/jobs/${jobId}/vtt`;
  player.appendChild(track);
  player.load();

  segmentsBody.innerHTML = "";
  manifest.segments.forEach((seg, index) => {
    const row = document.createElement("tr");
    row.addEventListener("click", () => {
      player.currentTime = Number(seg.reel_start);
      player.play().catch(() => {});
    });

    const cells = [
      [String(index + 1), "mono-sm"],
      [seg.source_timecode, "mono-sm"],
      [`${formatSeconds(seg.reel_start)}–${formatSeconds(seg.reel_end)}`, "mono-sm"],
      [Number(seg.score).toFixed(3), "mono-sm"],
      [Number(seg.text_score).toFixed(3), "mono-sm"],
      [Number(seg.visual_score).toFixed(3), "mono-sm"],
      [seg.transcript, ""],
    ];

    for (const [text, cls] of cells) {
      const td = document.createElement("td");
      td.textContent = text;
      if (cls) td.className = cls;
      row.appendChild(td);
    }
    segmentsBody.appendChild(row);
  });

  emptyState.classList.add("is-hidden");
  resultsSection.classList.remove("is-hidden");
}

async function pollJob(jobId) {
  try {
    const response = await fetch(`/api/jobs/${jobId}`);
    const job = await response.json();
    if (!response.ok) {
      throw new Error(job.detail || "Failed to fetch job status.");
    }

    const stageLabel = job.stage || job.status;
    setPillState("busy", stageLabel);
    setProgress(job.progress ?? 15, stageLabel);

    if (job.status === "done") {
      clearInterval(pollTimer);
      pollTimer = null;
      submitBtn.disabled = false;
      setProgress(100, "Complete");
      setPillState("ready", `${job.duration}s reel ready`);
      renderResults(job);
    } else if (job.status === "error") {
      clearInterval(pollTimer);
      pollTimer = null;
      submitBtn.disabled = false;
      showError(job.error || "Reel generation failed.");
    }
  } catch (err) {
    clearInterval(pollTimer);
    pollTimer = null;
    submitBtn.disabled = false;
    showError(err.message);
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearError();
  clearInfo();
  clearAllTimers();
  activeJobId = null;

  const body = new FormData();
  body.append("mode", currentMode);
  body.append("archive_links", archiveLinksEl.value);
  body.append("budget", document.getElementById("budget").value);
  body.append("min_clip", document.getElementById("min-clip").value);
  body.append("max_clip", document.getElementById("max-clip").value);
  body.append("visual_weight", visualWeightEl.value);
  body.append("transcribe", document.getElementById("transcribe").value);

  if (currentMode === "local") {
    const files = Array.from(videoFilesEl.files || []);
    const captionsFile = captionsFileEl.files[0];
    if (!files.length) {
      showError("Choose at least one local video file first.");
      return;
    }
    files.forEach((f) => body.append("videos", f));
    if (captionsFile) {
      body.append("captions", captionsFile);
    }
  }

  submitBtn.disabled = true;
  resultsSection.classList.add("is-hidden");
  emptyState.classList.add("is-hidden");
  setPillState("busy", "Starting job...");
  setProgress(5, "Uploading and queueing job...");

  try {
    const response = await fetch("/api/jobs", {
      method: "POST",
      body,
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Could not start job.");
    }
    setPillState("busy", "Queued...");
    setProgress(10, "Queued...");
    pollTimer = setInterval(() => pollJob(payload.job_id), 1500);
    pollJob(payload.job_id);
  } catch (err) {
    submitBtn.disabled = false;
    showError(err.message);
  }
});

initDemoPage();
initDefaults();