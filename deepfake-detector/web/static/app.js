(() => {
  "use strict";

  const AUDIO_UNAVAILABLE_MSG = "Model checkpoint unavailable — inference disabled.";
  const MILESTONE3_MSG = "Cross-modal attention and multimodal fusion are scheduled for Milestone 3.";
  const DEMO_NOTICE_DEFAULT = "DEMO MODE: Synthetic/sample media — not real forensic evidence.";

  const VIDEO_EXTS = [".mp4", ".avi", ".mov", ".mkv", ".webm"];
  const AUDIO_EXTS = [".wav", ".flac", ".mp3", ".ogg", ".m4a"];

  const state = {
    activeTab: "overview",
    modelsStatus: null,
    healthData: null,
    experiments: [],
    latestExperiment: null,
    selectedExperimentId: "",
    videoFile: null,
    videoObjectUrl: null,
    videoResult: null,
    videoBusy: false,
    audioFile: null,
    audioObjectUrl: null,
    audioResult: null,
    audioBusy: false,
  };

  /* -----------------------------------------------------------
   * Utilities
   * ----------------------------------------------------------- */
  function el(id) {
    return document.getElementById(id);
  }

  function escapeHtml(value) {
    if (value === null || value === undefined) return "";
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function getExt(filename) {
    const idx = filename.lastIndexOf(".");
    return idx >= 0 ? filename.slice(idx).toLowerCase() : "";
  }

  function formatProb(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "N/A";
    return Number(val).toFixed(4);
  }

  function formatPct(val, decimals = 1) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "N/A";
    const num = Number(val);
    const pct = num <= 1.0 && num >= 0 ? num * 100 : num;
    return `${pct.toFixed(decimals)}%`;
  }

  function formatMetricPct(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "N/A";
    const num = Number(val);
    const pct = num <= 1.0 && num >= 0 ? num * 100 : num;
    return `${pct.toFixed(2)}%`;
  }

  function formatNumber(val, decimals = 4) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "N/A";
    return Number(val).toFixed(decimals);
  }

  function verdictCssClass(verdict) {
    const v = String(verdict || "").toUpperCase();
    if (v === "REAL") return "verdict-real";
    if (v === "DEEPFAKE") return "verdict-fake";
    if (v.includes("UNAVAILABLE") || v.includes("DISABLED")) return "verdict-disabled";
    return "verdict-uncertain";
  }

  function verdictBadgeClass(verdict) {
    const v = String(verdict || "").toUpperCase();
    if (v === "REAL") return "badge-green";
    if (v === "DEEPFAKE") return "badge-red";
    if (v.includes("UNAVAILABLE") || v.includes("DISABLED")) return "badge-muted";
    return "badge-amber";
  }

  function downloadJson(obj, filename) {
    const blob = new Blob([JSON.stringify(obj, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  async function fetchJson(url, options = {}) {
    const res = await fetch(url, options);
    let data = null;
    try {
      data = await res.json();
    } catch {
      data = null;
    }
    if (!res.ok) {
      const msg = (data && (data.error || data.message)) || `Request failed (${res.status})`;
      throw new Error(msg);
    }
    return data || {};
  }

  /* -----------------------------------------------------------
   * Navigation Tabs
   * ----------------------------------------------------------- */
  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });

    if (tabName === "overview") {
      loadOverviewData();
    } else if (tabName === "performance") {
      loadExperimentsList();
    } else if (tabName === "multimodal") {
      loadModelsStatus().then(renderMultimodalTab);
    }
  }

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  /* -----------------------------------------------------------
   * Models & Health Status Normalization
   * ----------------------------------------------------------- */
  function normalizeModelsStatus(statusPayload, healthPayload) {
    const raw = statusPayload || {};
    const healthAvail = (healthPayload && healthPayload.model_availability) || {};

    const visualRaw =
      raw.visual ||
      raw.mobilenetv2 ||
      (raw.models && raw.models.mobilenetv2) ||
      healthAvail.mobilenetv2 ||
      {};

    const audioRaw =
      raw.audio ||
      raw.efficientnetb0 ||
      (raw.models && raw.models.efficientnetb0) ||
      healthAvail.efficientnetb0 ||
      {};

    const mmRaw = raw.multimodal || {};

    const visual = {
      name: visualRaw.name || "MobileNetV2",
      available: Boolean(visualRaw.available),
      trained: Boolean(visualRaw.trained ?? visualRaw.available),
      loaded: Boolean(visualRaw.loaded),
      checkpoint_path: visualRaw.checkpoint_path || visualRaw.configured_path || "N/A",
      size_mb: visualRaw.size_mb ?? null,
      status: visualRaw.status || (visualRaw.available ? "available" : "unavailable"),
      note:
        visualRaw.note ||
        visualRaw.message ||
        (visualRaw.available
          ? "Visual face classification checkpoint ready."
          : "Visual checkpoint unavailable."),
    };

    const audioAvailable = Boolean(audioRaw.available);
    const audio = {
      name: audioRaw.name || "EfficientNetB0",
      available: audioAvailable,
      trained: Boolean(audioRaw.trained ?? audioAvailable),
      loaded: Boolean(audioRaw.loaded),
      checkpoint_path: audioRaw.checkpoint_path ?? audioRaw.configured_path ?? null,
      size_mb: audioRaw.size_mb ?? null,
      status: audioRaw.status || (audioAvailable ? "available" : "unavailable"),
      message: audioAvailable
        ? audioRaw.message || audioRaw.note || "Audio spectrogram checkpoint ready."
        : audioRaw.message || AUDIO_UNAVAILABLE_MSG,
    };

    const multimodal = {
      enabled: Boolean(mmRaw.enabled),
      scheduled_milestone: mmRaw.scheduled_milestone || "Milestone 3",
      message: mmRaw.message || MILESTONE3_MSG,
    };

    return { visual, audio, multimodal };
  }

  async function loadModelsStatus() {
    const [healthRes, statusRes] = await Promise.allSettled([
      fetchJson("/api/health"),
      fetchJson("/api/models/status"),
    ]);

    if (healthRes.status === "fulfilled") {
      state.healthData = healthRes.value;
    }
    const statusJson = statusRes.status === "fulfilled" ? statusRes.value : null;
    state.modelsStatus = normalizeModelsStatus(statusJson, state.healthData);

    updateTopbarHealth();
    return state.modelsStatus;
  }

  function updateTopbarHealth() {
    const dot = el("health-dot");
    const text = el("status-text");
    const subtitle = el("header-subtitle");
    const norm = state.modelsStatus;

    if (!norm && !state.healthData) {
      dot.className = "status-dot dot-red";
      text.textContent = "Backend Offline";
      return;
    }

    const visOk = norm ? norm.visual.available : false;
    const audOk = norm ? norm.audio.available : false;

    if (visOk && audOk) {
      dot.className = "status-dot dot-green";
      text.textContent = "Visual + Audio Online";
      subtitle.textContent = "Forensic Investigation Console • Visual & Audio Branches Active";
    } else if (visOk) {
      dot.className = "status-dot dot-green";
      text.textContent = "Visual Online • Audio Disabled";
      subtitle.textContent = "Forensic Investigation Console • Visual Branch Active, Audio Checkpoint Unavailable";
    } else if (audOk) {
      dot.className = "status-dot dot-amber";
      text.textContent = "Audio Online • Visual Missing";
      subtitle.textContent = "Forensic Investigation Console • Audio Branch Active";
    } else {
      dot.className = "status-dot dot-red";
      text.textContent = "Degraded • No Checkpoints";
      subtitle.textContent = "Forensic Investigation Console • No Trained Checkpoints Loaded";
    }
  }

  /* -----------------------------------------------------------
   * 1. OVERVIEW TAB
   * ----------------------------------------------------------- */
  async function loadOverviewData() {
    const [norm, experiments, _hist] = await Promise.all([
      loadModelsStatus(),
      fetchExperimentsSummary(),
      loadHistory(),
    ]);

    renderOverviewCards(norm, experiments);
  }

  function renderOverviewCards(norm, experiments) {
    // Visual Branch card
    const v = norm.visual;
    const vBadge = el("ov-visual-badge");
    const isSmoke = /smoke/i.test(v.note || "");
    if (!v.available) {
      vBadge.className = "badge badge-red mono";
      vBadge.textContent = "Unavailable";
    } else if (isSmoke) {
      vBadge.className = "badge badge-amber mono";
      vBadge.textContent = "Smoke Checkpoint";
    } else {
      vBadge.className = "badge badge-green mono";
      vBadge.textContent = "Available";
    }
    el("ov-visual-status").textContent = v.available
      ? `Available (${v.loaded ? "Loaded in memory" : "Ready on disk"})`
      : `Unavailable (${v.status})`;
    el("ov-visual-path").textContent = v.checkpoint_path || "None";
    el("ov-visual-size").textContent = v.size_mb !== null ? `${Number(v.size_mb).toFixed(2)} MB` : "—";
    el("ov-visual-note").textContent = v.note || "—";

    // Audio Branch card
    const a = norm.audio;
    const aBadge = el("ov-audio-badge");
    if (a.available) {
      aBadge.className = "badge badge-green mono";
      aBadge.textContent = "Available";
      el("ov-audio-status").textContent = `Available (${a.loaded ? "Loaded in memory" : "Ready on disk"})`;
    } else {
      aBadge.className = "badge badge-muted mono";
      aBadge.textContent = "Disabled";
      el("ov-audio-status").textContent = AUDIO_UNAVAILABLE_MSG;
    }
    el("ov-audio-path").textContent = a.checkpoint_path || "null (not configured)";
    el("ov-audio-size").textContent = a.size_mb !== null ? `${Number(a.size_mb).toFixed(2)} MB` : "—";
    el("ov-audio-note").textContent = a.message || AUDIO_UNAVAILABLE_MSG;

    // Dataset & Latest Experiment cards
    const expBadge = el("ov-exp-badge");
    const expBody = el("ov-exp-body");
    const dsBadge = el("ov-dataset-badge");

    if (!experiments || experiments.length === 0) {
      dsBadge.className = "badge badge-muted mono";
      dsBadge.textContent = "Pending";
      el("ov-dataset-name").textContent = "No evaluated dataset artifacts found";
      el("ov-dataset-split").textContent = "Subject + source-clip leakage-free (configured)";
      el("ov-dataset-identity").textContent = "Unverified (no evaluation run yet)";
      el("ov-dataset-counts").textContent = "—";

      expBadge.className = "badge badge-muted mono";
      expBadge.textContent = "None";
      expBody.innerHTML = `<p class="muted-text">No held-out evaluation experiments recorded yet. Run <code>scripts/train_visual.py</code> or <code>scripts/train_audio.py</code> to generate real metrics.</p>`;
      return;
    }

    const latest =
      (state.latestExperiment && state.latestExperiment.available ? state.latestExperiment : null) ||
      experiments[0];
    const meta = latest.metadata || {};
    const metrics = latest.metrics || latest.summary_metrics || {};

    const idValid = meta.identity_independent_valid ?? latest.identity_independent_valid ?? metrics.identity_independent_valid;
    if (idValid === true) {
      dsBadge.className = "badge badge-green mono";
      dsBadge.textContent = "Validated";
      el("ov-dataset-identity").textContent = "PASS (0 subject/clip overlaps)";
    } else if (idValid === false) {
      dsBadge.className = "badge badge-red mono";
      dsBadge.textContent = "Leakage Warning";
      el("ov-dataset-identity").textContent = "FAIL (identity overlap detected)";
    } else {
      dsBadge.className = "badge badge-muted mono";
      dsBadge.textContent = "Recorded";
      el("ov-dataset-identity").textContent = "Not recorded in metadata";
    }

    el("ov-dataset-name").textContent =
      meta.dataset_name
        ? `${meta.dataset_name}${meta.dataset_version ? ` (v${meta.dataset_version})` : ""}`
        : latest.dataset_name || latest.name || latest.exp_id || latest.id;
    el("ov-dataset-split").textContent = meta.split_strategy || "Subject + clip connected-components";
    const splits = meta.split_counts || {};
    const splitStr =
      splits.train !== undefined || splits.test !== undefined
        ? `train=${splits.train ?? "?"} / val=${splits.val ?? "?"} / test=${splits.test ?? "?"}`
        : meta.total_samples !== undefined
        ? `${meta.total_samples} samples`
        : "—";
    el("ov-dataset-counts").textContent = splitStr;

    expBadge.className = "badge badge-blue mono";
    expBadge.textContent = latest.branch || latest.exp_id || latest.id || "Recorded";

    const hasEval = latest.has_evaluation !== undefined
      ? Boolean(latest.has_evaluation)
      : metrics.accuracy !== undefined && metrics.accuracy !== null;

    if (!hasEval) {
      expBody.innerHTML = `
        <div class="muted-text" style="margin-bottom:6px;"><strong>${escapeHtml(latest.name || latest.exp_id || latest.id)}</strong></div>
        <p class="muted-text">${escapeHtml(latest.note || "No full evaluation metrics.json available yet.")}</p>
      `;
      return;
    }

    const acc = metrics.accuracy;
    const auc = metrics.roc_auc ?? metrics.auc;
    const f1 = metrics.f1_score ?? metrics.f1;
    const spec = metrics.specificity;

    expBody.innerHTML = `
      <div class="muted-text"><strong>${escapeHtml(latest.name || latest.exp_id || latest.id)}</strong></div>
      <div class="exp-mini-kpis">
        <div class="mini-kpi"><div class="mini-kpi-val mono">${formatMetricPct(acc)}</div><div class="mini-kpi-lbl">Accuracy</div></div>
        <div class="mini-kpi"><div class="mini-kpi-val mono">${formatNumber(auc, 4)}</div><div class="mini-kpi-lbl">ROC-AUC</div></div>
        <div class="mini-kpi"><div class="mini-kpi-val mono">${formatNumber(f1, 4)}</div><div class="mini-kpi-lbl">F1-Score</div></div>
        <div class="mini-kpi"><div class="mini-kpi-val mono">${formatMetricPct(spec)}</div><div class="mini-kpi-lbl">Specificity</div></div>
      </div>
    `;
  }

  async function loadHistory() {
    const tbody = el("overview-history-tbody");
    try {
      const data = await fetchJson("/api/history");
      const items = data.items || [];
      if (items.length === 0) {
        tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">No forensic investigations recorded yet.</td></tr>`;
        return;
      }
      tbody.innerHTML = items
        .map((item) => {
          const verdict = item.verdict || "UNCERTAIN / NEEDS REVIEW";
          const bCls = verdictBadgeClass(verdict);
          const prob = formatProb(item.prediction_probability ?? item.audio_probability);
          const confText =
            verdict === "UNCERTAIN / NEEDS REVIEW" && item.ambiguity_score !== undefined
              ? `${Number(item.ambiguity_score).toFixed(1)}% ambiguity`
              : item.confidence !== undefined
              ? `${Number(item.confidence).toFixed(1)}% confidence`
              : "—";
          const origin = item.demo_mode
            ? `<span class="badge badge-amber mono">DEMO MODE</span>`
            : `<span class="badge badge-muted mono">Upload</span>`;
          return `
            <tr>
              <td class="mono">${escapeHtml(item.analyzed_at || "—")}</td>
              <td>${escapeHtml(item.filename || "—")}</td>
              <td class="mono">${escapeHtml((item.input_type || "—").toUpperCase())}</td>
              <td><span class="badge ${bCls}">${escapeHtml(verdict)}</span></td>
              <td class="mono">${prob}</td>
              <td class="mono">${escapeHtml(confText)}</td>
              <td>${origin}</td>
            </tr>
          `;
        })
        .join("");
    } catch {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">Unable to load investigation history.</td></tr>`;
    }
  }

  el("clear-history-btn").addEventListener("click", async () => {
    try {
      await fetchJson("/api/history/clear", { method: "POST" });
      await loadHistory();
    } catch {
      // Ignore transient error
    }
  });

  el("overview-refresh-btn").addEventListener("click", () => loadOverviewData());
  el("ov-goto-perf-btn").addEventListener("click", () => switchTab("performance"));

  el("demo-video-btn").addEventListener("click", () => {
    switchTab("video");
    runDemoInvestigation("video");
  });

  el("demo-audio-btn").addEventListener("click", () => {
    switchTab("audio");
    runDemoInvestigation("audio");
  });

  /* -----------------------------------------------------------
   * Background Job Submission & Polling
   * ----------------------------------------------------------- */
  function updateJobUI(prefix, visible, progress = 0, label = "", meta = "") {
    const box = el(`${prefix}-job-status`);
    if (!visible) {
      box.classList.add("hidden");
      return;
    }
    box.classList.remove("hidden");
    const pct = Math.max(0, Math.min(100, Number(progress) || 0));
    el(`${prefix}-job-label`).textContent = label || "Processing...";
    el(`${prefix}-job-pct`).textContent = `${Math.round(pct)}%`;
    el(`${prefix}-job-bar`).style.width = `${pct}%`;
    el(`${prefix}-job-meta`).textContent = meta || "";
  }

  async function pollJob(jobId, prefix) {
    const maxAttempts = 360; // up to 3 minutes at 500ms
    for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
      const job = await fetchJson(`/api/jobs/${encodeURIComponent(jobId)}`);
      const status = String(job.status || "").toLowerCase();
      const progress = job.progress ?? (status === "completed" || status === "done" ? 100 : 25);
      const stage = job.stage || job.message || status || "Running...";

      updateJobUI(prefix, true, progress, stage, `Job ID: ${jobId} • Status: ${status}`);

      if (status === "completed" || status === "done" || status === "succeeded") {
        return job.result || job;
      }
      if (status === "failed" || status === "error") {
        throw new Error(job.error || job.message || "Investigation job failed.");
      }

      await new Promise((resolve) => setTimeout(resolve, 500));
    }
    throw new Error("Investigation timed out while polling job status.");
  }

  async function submitAndTrack(endpoint, fetchOptions, prefix) {
    updateJobUI(prefix, true, 10, "Submitting investigation job...", "");
    const initial = await fetchJson(endpoint, fetchOptions);
    if (initial.job_id) {
      return await pollJob(initial.job_id, prefix);
    }
    updateJobUI(prefix, true, 100, "Completed", "");
    return initial.result || initial;
  }

  /* -----------------------------------------------------------
   * 2. VIDEO INVESTIGATION TAB
   * ----------------------------------------------------------- */
  const videoDropzone = el("video-dropzone");
  const videoFileInput = el("video-file-input");

  function setVideoError(msg) {
    const banner = el("video-error-banner");
    if (!msg) {
      banner.textContent = "";
      banner.classList.add("hidden");
    } else {
      banner.textContent = msg;
      banner.classList.remove("hidden");
    }
  }

  function setVideoBusy(busy) {
    state.videoBusy = busy;
    el("video-analyze-btn").disabled = busy || !state.videoFile;
    el("video-demo-btn").disabled = busy;
    el("video-spinner").classList.toggle("hidden", !busy);
  }

  function setSelectedVideoFile(file) {
    setVideoError("");
    state.videoFile = file;
    if (state.videoObjectUrl) {
      URL.revokeObjectURL(state.videoObjectUrl);
      state.videoObjectUrl = null;
    }

    if (!file) {
      el("video-dropzone-prompt").classList.remove("hidden");
      el("video-preview-wrapper").classList.add("hidden");
      el("video-player").removeAttribute("src");
      el("video-analyze-btn").disabled = true;
      return;
    }

    const ext = getExt(file.name);
    if (!VIDEO_EXTS.includes(ext)) {
      setVideoError(`Unsupported video format '${ext || "unknown"}'. Allowed: ${VIDEO_EXTS.join(", ")}`);
      state.videoFile = null;
      return;
    }

    state.videoObjectUrl = URL.createObjectURL(file);
    el("video-dropzone-prompt").classList.add("hidden");
    el("video-preview-wrapper").classList.remove("hidden");
    const player = el("video-player");
    player.src = state.videoObjectUrl;
    el("video-selected-name").textContent = `${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;
    el("video-analyze-btn").disabled = state.videoBusy;
  }

  el("video-browse-btn").addEventListener("click", () => videoFileInput.click());
  el("video-clear-btn").addEventListener("click", () => {
    videoFileInput.value = "";
    setSelectedVideoFile(null);
  });
  videoFileInput.addEventListener("change", (e) => {
    if (e.target.files.length > 0) setSelectedVideoFile(e.target.files[0]);
  });

  videoDropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    videoDropzone.classList.add("dragover");
  });
  videoDropzone.addEventListener("dragleave", () => videoDropzone.classList.remove("dragover"));
  videoDropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    videoDropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) setSelectedVideoFile(e.dataTransfer.files[0]);
  });

  el("video-analyze-btn").addEventListener("click", async () => {
    if (!state.videoFile || state.videoBusy) return;
    setVideoError("");
    setVideoBusy(true);
    try {
      const form = new FormData();
      form.append("file", state.videoFile);
      const result = await submitAndTrack("/api/investigate/video", { method: "POST", body: form }, "video");
      renderVideoResult(result);
      loadHistory();
    } catch (err) {
      setVideoError(err.message || "Video investigation failed.");
      updateJobUI("video", false);
    } finally {
      setVideoBusy(false);
    }
  });

  el("video-demo-btn").addEventListener("click", () => runDemoInvestigation("video"));

  function renderVideoResult(data) {
    state.videoResult = data;
    el("video-results-empty").classList.add("hidden");
    el("video-results-content").classList.remove("hidden");

    // Demo notice
    const isDemo = Boolean(data.demo_mode);
    el("video-demo-banner").classList.toggle("hidden", !isDemo);
    if (isDemo) {
      el("video-demo-text").textContent = data.demo_notice || DEMO_NOTICE_DEFAULT;
    }

    // If demo mode provides a server media URL and no local file is loaded, attach to player
    const remoteVideoUrl = data.media_url || data.video_url;
    if (remoteVideoUrl && !state.videoFile) {
      el("video-dropzone-prompt").classList.add("hidden");
      el("video-preview-wrapper").classList.remove("hidden");
      el("video-player").src = remoteVideoUrl;
      el("video-selected-name").textContent = data.filename || "Demo Video Sample";
    }

    const visualSection = data.visual || data;
    const verdict = visualSection.verdict || data.verdict || "UNCERTAIN / NEEDS REVIEW";
    const verdictEl = el("video-verdict-badge");
    verdictEl.textContent = verdict;
    verdictEl.className = `verdict-title ${verdictCssClass(verdict)}`;

    const meta = visualSection.video_metadata || data.video_metadata || {};
    const activeModels = visualSection.active_models || data.active_models || Object.keys(visualSection.model_probabilities || {});
    el("video-verdict-meta").textContent = `${data.filename || "video"} • Model(s): ${activeModels.length ? activeModels.join(", ") : "none"} • ${data.analyzed_at || ""}`;

    const prob = visualSection.prediction_probability ?? visualSection.aggregated_visual_score ?? data.prediction_probability;
    el("video-prob-val").textContent = formatProb(prob);

    const scoreLabel = visualSection.score_label || data.score_label || "Ambiguity / Confidence";
    el("video-score-label").textContent = scoreLabel;
    const conf = visualSection.confidence ?? data.confidence;
    const amb = visualSection.ambiguity_score ?? data.ambiguity_score;
    if (verdict === "UNCERTAIN / NEEDS REVIEW") {
      el("video-confidence-val").textContent = amb !== undefined ? `${Number(amb).toFixed(1)}%` : "N/A";
      el("video-ambiguity-sub").textContent = `Decisiveness: ${conf !== undefined ? Number(conf).toFixed(1) : "0.0"}%`;
    } else {
      el("video-confidence-val").textContent = conf !== undefined ? `${Number(conf).toFixed(1)}%` : "N/A";
      el("video-ambiguity-sub").textContent = `Ambiguity: ${amb !== undefined ? Number(amb).toFixed(1) : "0.0"}%`;
    }

    const analyzedFaces = meta.analyzed_faces ?? 0;
    const sampledFrames = meta.sampled_frames ?? (visualSection.frame_predictions || []).length;
    el("video-faces-val").textContent = String(analyzedFaces);
    el("video-sampled-val").textContent = `${sampledFrames} sampled / ${meta.total_frames ?? "?"} total frames`;

    const agg = visualSection.aggregation || data.aggregation || {};
    el("video-agg-val").textContent = agg.aggregation_method || "top_k_suspicious";
    el("video-peak-val").textContent =
      analyzedFaces > 0 && agg.max_fused_probability !== undefined
        ? `Peak frame: ${Number(agg.max_fused_probability).toFixed(4)}`
        : "Peak frame: N/A";

    el("video-rationale-text").textContent = visualSection.reason || data.reason || "";
    const lims = visualSection.limitations || data.limitations || [];
    el("video-limitations-list").innerHTML = lims.map((l) => `<li>${escapeHtml(l)}</li>`).join("");
    el("video-disclaimer-text").textContent = visualSection.disclaimer || data.disclaimer || "";

    const frames = visualSection.frame_predictions || data.frame_predictions || [];
    renderTimelineChart(el("video-timeline-chart"), frames);
    renderVideoFramesTable(frames);

    const sampleFrames = data.sample_frames || (data.evidence && data.evidence.sample_frames) || [];
    renderSampleFrameGallery(sampleFrames);

    const audioEvidence = data.audio_evidence || data.audio || (data.evidence && data.evidence.audio) || null;
    const audioAnalysis = data.audio_analysis || null;
    renderVideoAudioPreview(audioEvidence, audioAnalysis);
  }

  function renderTimelineChart(container, frames) {
    const valid = (frames || []).filter((f) => f.face_detected && f.fused_probability !== null && f.fused_probability !== undefined);
    if (valid.length === 0) {
      container.innerHTML = `<div class="muted-text mono" style="padding:28px;text-align:center;">No detectable faces found in sampled frames — visual score timeline unavailable.</div>`;
      return;
    }

    const w = 680;
    const h = 130;
    const padX = 28;
    const padY = 14;
    const plotW = w - padX * 2;
    const plotH = h - padY * 2;
    const stepX = valid.length > 1 ? plotW / (valid.length - 1) : 0;

    const yFor = (p) => padY + (1 - Math.max(0, Math.min(1, Number(p)))) * plotH;

    const points = valid
      .map((f, idx) => `${(padX + idx * stepX).toFixed(1)},${yFor(f.fused_probability).toFixed(1)}`)
      .join(" ");

    const dots = valid
      .map((f, idx) => {
        const cx = (padX + idx * stepX).toFixed(1);
        const p = Number(f.fused_probability);
        const cy = yFor(p).toFixed(1);
        const color = p > 0.65 ? "#f85149" : p < 0.35 ? "#2ea043" : "#d29922";
        return `<circle cx="${cx}" cy="${cy}" r="3.5" fill="${color}"><title>Frame #${f.frame_number} (${escapeHtml(f.timestamp_str || "")}) — Visual Prob: ${p.toFixed(4)}</title></circle>`;
      })
      .join("");

    const yFake = yFor(0.65).toFixed(1);
    const yReal = yFor(0.35).toFixed(1);

    container.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:140px;display:block;" role="img" aria-label="Frame-by-frame visual probability timeline">
        <line x1="${padX}" y1="${padY}" x2="${padX}" y2="${h - padY}" stroke="#30363d" stroke-width="1"/>
        <line x1="${padX}" y1="${h - padY}" x2="${w - padX}" y2="${h - padY}" stroke="#30363d" stroke-width="1"/>
        <line x1="${padX}" y1="${yFake}" x2="${w - padX}" y2="${yFake}" stroke="#f85149" stroke-opacity="0.45" stroke-dasharray="4 4"/>
        <line x1="${padX}" y1="${yReal}" x2="${w - padX}" y2="${yReal}" stroke="#2ea043" stroke-opacity="0.45" stroke-dasharray="4 4"/>
        <text x="4" y="${Number(yFake) + 3}" fill="#8b949e" font-size="9" font-family="monospace">0.65</text>
        <text x="4" y="${Number(yReal) + 3}" fill="#8b949e" font-size="9" font-family="monospace">0.35</text>
        <polyline fill="none" stroke="#58a6ff" stroke-width="1.8" points="${points}"/>
        ${dots}
      </svg>
    `;
  }

  function renderVideoFramesTable(frames) {
    const tbody = el("video-frames-tbody");
    if (!frames || frames.length === 0) {
      tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">No sampled frames recorded.</td></tr>`;
      return;
    }

    tbody.innerHTML = frames
      .map((rec) => {
        const prob =
          rec.fused_probability === null || rec.fused_probability === undefined
            ? "—"
            : Number(rec.fused_probability).toFixed(4);
        const cls = rec.frame_classification || "NO_FACE";
        const bCls =
          cls === "REAL"
            ? "badge-green"
            : cls === "DEEPFAKE"
            ? "badge-red"
            : rec.face_detected
            ? "badge-amber"
            : "badge-muted";
        const displayStatus = cls === "DEEPFAKE" ? "ELEVATED SCORE" : cls;

        return `
          <tr>
            <td class="mono">#${escapeHtml(rec.frame_number)}</td>
            <td class="mono">${escapeHtml(rec.timestamp_str || "00:00.00")}</td>
            <td>${rec.face_detected ? "Detected" : "None"}</td>
            <td class="mono">${prob}</td>
            <td><span class="badge ${bCls}">${escapeHtml(displayStatus)}</span></td>
          </tr>
        `;
      })
      .join("");
  }

  function renderSampleFrameGallery(sampleFrames) {
    const gallery = el("video-sample-gallery");
    const countBadge = el("video-gallery-count");
    const items = sampleFrames || [];
    countBadge.textContent = `${items.length} frame${items.length === 1 ? "" : "s"}`;

    if (items.length === 0) {
      gallery.innerHTML = `<div class="muted-text">No sample frame thumbnails returned for this video.</div>`;
      return;
    }

    gallery.innerHTML = items
      .map((item) => {
        const uri = item.image_data_uri || item.data_uri || "";
        const probStr =
          item.visual_probability !== null && item.visual_probability !== undefined
            ? Number(item.visual_probability).toFixed(4)
            : "N/A";
        const faceBadge = item.face_detected
          ? `<span class="badge badge-green">Face</span>`
          : `<span class="badge badge-muted">No Face</span>`;
        return `
          <div class="frame-thumb">
            ${uri ? `<img src="${uri}" alt="Frame ${escapeHtml(item.frame_number)} preview" />` : `<div class="empty-cell">No preview</div>`}
            <div class="frame-thumb-meta">
              <div class="frame-thumb-top">
                <span class="mono">#${escapeHtml(item.frame_number)} &bull; ${escapeHtml(item.timestamp_str || "00:00.00")}</span>
                ${faceBadge}
              </div>
              <div class="mono muted-text">Prob: ${probStr}</div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  function renderVideoAudioPreview(audioEv, audioAnalysis) {
    const badge = el("video-audio-badge");
    const container = el("video-audio-preview");
    const analysis = audioAnalysis || audioEv || {};
    const hasAudio = audioEv ? audioEv.has_audio !== false : Boolean(analysis.has_audio);

    if (!audioEv && !audioAnalysis) {
      badge.className = "badge badge-muted mono";
      badge.textContent = "No Audio Stream";
      container.innerHTML = `
        <div class="notice-banner notice-muted">
          <strong>No audio stream detected</strong>
          <span>This video container does not contain an extractable audio stream.</span>
        </div>
      `;
      return;
    }

    if (!hasAudio) {
      badge.className = "badge badge-muted mono";
      badge.textContent = "No Audio Stream";
      container.innerHTML = `
        <div class="notice-banner notice-muted">
          <strong>No audio stream detected</strong>
          <span>This video container does not contain an extractable audio stream.</span>
        </div>
      `;
      return;
    }

    badge.className = "badge badge-blue mono";
    badge.textContent = audioEv && audioEv.sample_rate ? `${audioEv.sample_rate} Hz` : "Audio Stream Present";

    const audioModelAvail = Boolean(analysis.model_available);
    const audioProb = analysis.audio_probability ?? analysis.prediction_probability;
    const modelNotice = audioModelAvail
      ? `<div class="notice-banner notice-green" style="margin-bottom:12px;">Audio Verdict: <strong>${escapeHtml(analysis.verdict || "N/A")}</strong> (Prob: ${formatProb(audioProb)})</div>`
      : `<div class="notice-banner notice-muted" style="margin-bottom:12px;"><strong>Audio Branch:</strong> ${escapeHtml(analysis.model_status || AUDIO_UNAVAILABLE_MSG)}</div>`;

    container.innerHTML = `
      ${modelNotice}
      <div class="evidence-grid">
        <div>
          <div class="eyebrow" style="margin-bottom:6px;">EXTRACTED WAVEFORM</div>
          <div id="video-audio-waveform-box" class="svg-chart-box"></div>
        </div>
        <div>
          <div class="eyebrow" style="margin-bottom:6px;">MEL-SPECTROGRAM PREVIEW</div>
          <div class="spectrogram-box">
            ${
              audioEv && audioEv.spectrogram_image_data_uri
                ? `<img src="${audioEv.spectrogram_image_data_uri}" alt="Extracted video audio Mel-spectrogram" />`
                : `<span class="muted-text">Spectrogram preview unavailable.</span>`
            }
          </div>
        </div>
      </div>
    `;

    const waveformPts = (audioEv && (audioEv.waveform || audioEv.waveform_points)) || [];
    renderWaveformSvg(el("video-audio-waveform-box"), waveformPts);
  }

  el("video-export-json-btn").addEventListener("click", () => {
    if (!state.videoResult) return;
    const payload = state.videoResult.forensic_report || state.videoResult;
    downloadJson(payload, `video_forensic_report_${state.videoResult.id || "result"}.json`);
  });

  /* -----------------------------------------------------------
   * 3. AUDIO INVESTIGATION TAB
   * ----------------------------------------------------------- */
  const audioDropzone = el("audio-dropzone");
  const audioFileInput = el("audio-file-input");

  function setAudioError(msg) {
    const banner = el("audio-error-banner");
    if (!msg) {
      banner.textContent = "";
      banner.classList.add("hidden");
    } else {
      banner.textContent = msg;
      banner.classList.remove("hidden");
    }
  }

  function setAudioBusy(busy) {
    state.audioBusy = busy;
    el("audio-analyze-btn").disabled = busy || !state.audioFile;
    el("audio-demo-btn").disabled = busy;
    el("audio-spinner").classList.toggle("hidden", !busy);
  }

  function setSelectedAudioFile(file) {
    setAudioError("");
    state.audioFile = file;
    if (state.audioObjectUrl) {
      URL.revokeObjectURL(state.audioObjectUrl);
      state.audioObjectUrl = null;
    }

    const player = el("audio-player");
    const vidNote = el("audio-video-note");

    if (!file) {
      el("audio-dropzone-prompt").classList.remove("hidden");
      el("audio-preview-wrapper").classList.add("hidden");
      player.classList.add("hidden");
      player.removeAttribute("src");
      vidNote.classList.add("hidden");
      el("audio-analyze-btn").disabled = true;
      return;
    }

    const ext = getExt(file.name);
    if (!AUDIO_EXTS.includes(ext) && !VIDEO_EXTS.includes(ext)) {
      setAudioError(`Unsupported format '${ext || "unknown"}'. Allowed: ${AUDIO_EXTS.concat(VIDEO_EXTS).join(", ")}`);
      state.audioFile = null;
      return;
    }

    el("audio-dropzone-prompt").classList.add("hidden");
    el("audio-preview-wrapper").classList.remove("hidden");
    el("audio-selected-name").textContent = `${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;

    if (AUDIO_EXTS.includes(ext)) {
      state.audioObjectUrl = URL.createObjectURL(file);
      player.src = state.audioObjectUrl;
      player.classList.remove("hidden");
      vidNote.classList.add("hidden");
    } else {
      player.classList.add("hidden");
      player.removeAttribute("src");
      vidNote.classList.remove("hidden");
    }

    el("audio-analyze-btn").disabled = state.audioBusy;
  }

  el("audio-browse-btn").addEventListener("click", () => audioFileInput.click());
  el("audio-clear-btn").addEventListener("click", () => {
    audioFileInput.value = "";
    setSelectedAudioFile(null);
  });
  audioFileInput.addEventListener("change", (e) => {
    if (e.target.files.length > 0) setSelectedAudioFile(e.target.files[0]);
  });

  audioDropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    audioDropzone.classList.add("dragover");
  });
  audioDropzone.addEventListener("dragleave", () => audioDropzone.classList.remove("dragover"));
  audioDropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    audioDropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) setSelectedAudioFile(e.dataTransfer.files[0]);
  });

  el("audio-analyze-btn").addEventListener("click", async () => {
    if (!state.audioFile || state.audioBusy) return;
    setAudioError("");
    setAudioBusy(true);
    try {
      const form = new FormData();
      form.append("file", state.audioFile);
      const result = await submitAndTrack("/api/investigate/audio", { method: "POST", body: form }, "audio");
      renderAudioResult(result);
      loadHistory();
    } catch (err) {
      setAudioError(err.message || "Audio investigation failed.");
      updateJobUI("audio", false);
    } finally {
      setAudioBusy(false);
    }
  });

  el("audio-demo-btn").addEventListener("click", () => runDemoInvestigation("audio"));

  function renderAudioResult(data) {
    state.audioResult = data;
    el("audio-results-empty").classList.add("hidden");
    el("audio-results-content").classList.remove("hidden");

    const isDemo = Boolean(data.demo_mode);
    el("audio-demo-banner").classList.toggle("hidden", !isDemo);
    if (isDemo) {
      el("audio-demo-text").textContent = data.demo_notice || DEMO_NOTICE_DEFAULT;
    }

    // If backend returns a playable audio URL (e.g., demo mode), load into <audio>
    const remoteAudioUrl = data.audio_url || data.media_url;
    if (remoteAudioUrl && !state.audioFile) {
      el("audio-dropzone-prompt").classList.add("hidden");
      el("audio-preview-wrapper").classList.remove("hidden");
      const player = el("audio-player");
      player.src = remoteAudioUrl;
      player.classList.remove("hidden");
      el("audio-video-note").classList.add("hidden");
      el("audio-selected-name").textContent = data.filename || "Demo Audio Sample";
    }

    const evidence = data.audio_evidence || data.evidence || {};
    const hasAudio = data.has_audio !== undefined ? Boolean(data.has_audio) : Boolean(evidence.has_audio ?? true);
    const missingBanner = el("audio-missing-banner");
    missingBanner.classList.toggle("hidden", hasAudio);
    if (!hasAudio) {
      el("audio-missing-text").textContent = data.reason || "No audio stream present in media.";
    }

    const modelAvailable = Boolean(data.model_available);
    const disabledBanner = el("audio-disabled-banner");
    disabledBanner.classList.toggle("hidden", modelAvailable);
    if (!modelAvailable) {
      el("audio-disabled-text").textContent = data.model_status || AUDIO_UNAVAILABLE_MSG;
    }

    const verdictEl = el("audio-verdict-badge");
    const verdictText = !hasAudio
      ? "NO AUDIO STREAM"
      : !modelAvailable
      ? "MODEL UNAVAILABLE (EVIDENCE EXTRACTED)"
      : data.verdict || "UNCERTAIN / NEEDS REVIEW";
    verdictEl.textContent = verdictText;
    verdictEl.className = `verdict-title ${verdictCssClass(verdictText)}`;

    el("audio-verdict-meta").textContent = `${data.filename || "audio"} • ${data.analyzed_at || ""}`;

    const prob = data.audio_probability ?? data.prediction_probability;
    el("audio-prob-val").textContent = modelAvailable && hasAudio ? formatProb(prob) : "Disabled";

    const conf = data.confidence;
    const amb = data.ambiguity_score;
    el("audio-score-label").textContent = data.score_label || "Confidence / Ambiguity";
    if (!modelAvailable || !hasAudio) {
      el("audio-confidence-val").textContent = "N/A";
      el("audio-ambiguity-sub").textContent = "Inference disabled";
    } else if (verdictText === "UNCERTAIN / NEEDS REVIEW") {
      el("audio-confidence-val").textContent = amb !== undefined ? `${Number(amb).toFixed(1)}%` : "N/A";
      el("audio-ambiguity-sub").textContent = `Confidence: ${conf !== undefined ? Number(conf).toFixed(1) : "0.0"}%`;
    } else {
      el("audio-confidence-val").textContent = conf !== undefined ? `${Number(conf).toFixed(1)}%` : "N/A";
      el("audio-ambiguity-sub").textContent = `Ambiguity: ${amb !== undefined ? Number(amb).toFixed(1) : "0.0"}%`;
    }

    const sr = data.sample_rate ?? evidence.sample_rate;
    const dur = data.duration_seconds ?? evidence.duration_seconds;
    el("audio-stream-val").textContent = hasAudio ? (sr ? `${sr} Hz mono` : "Detected") : "None";
    el("audio-duration-val").textContent = dur !== undefined && dur !== null ? `${Number(dur).toFixed(2)} s` : "—";

    const segments = data.segments || evidence.segments || [];
    el("audio-seg-count-val").textContent = String(segments.length);
    el("audio-rationale-text").textContent = data.reason || (modelAvailable ? "" : AUDIO_UNAVAILABLE_MSG);

    const waveform = data.waveform || evidence.waveform || data.waveform_points || [];
    renderWaveformSvg(el("audio-waveform-chart"), hasAudio ? waveform : []);

    const specUri = data.spectrogram_image_data_uri || evidence.spectrogram_image_data_uri || "";
    const specWrap = el("audio-spectrogram-wrap");
    if (hasAudio && specUri) {
      specWrap.innerHTML = `<img src="${specUri}" alt="Log-Mel spectrogram evidence" />`;
    } else {
      specWrap.innerHTML = `<span class="muted-text">${hasAudio ? "Mel-spectrogram preview unavailable." : "No audio stream to generate spectrogram."}</span>`;
    }

    renderAudioSegmentsTable(segments, modelAvailable);
  }

  function renderWaveformSvg(container, waveform) {
    const pts = waveform || [];
    if (!pts || pts.length === 0) {
      container.innerHTML = `<div class="muted-text mono" style="padding:36px 12px;text-align:center;">No waveform samples available.</div>`;
      return;
    }

    const w = 560;
    const h = 130;
    const midY = h / 2;
    const padX = 10;
    const plotW = w - padX * 2;

    const amplitudes = pts.map((pt) => (typeof pt === "number" ? pt : Number(pt.amplitude ?? pt.y ?? 0)));
    const maxAbs = Math.max(0.001, ...amplitudes.map((v) => Math.abs(v)));
    const stepX = amplitudes.length > 1 ? plotW / (amplitudes.length - 1) : 0;

    const polyPoints = amplitudes
      .map((amp, i) => {
        const x = padX + i * stepX;
        const norm = amp / maxAbs;
        const y = midY - norm * (midY - 12);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

    const lastPt = pts[pts.length - 1];
    const totalSec = typeof lastPt === "object" && lastPt.time_sec !== undefined ? Number(lastPt.time_sec).toFixed(2) : null;

    container.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:140px;display:block;" role="img" aria-label="Audio waveform plot">
        <line x1="${padX}" y1="${midY}" x2="${w - padX}" y2="${midY}" stroke="#30363d" stroke-width="1"/>
        <polyline fill="none" stroke="#58a6ff" stroke-width="1.4" points="${polyPoints}"/>
        ${totalSec ? `<text x="${w - padX}" y="${h - 4}" text-anchor="end" fill="#8b949e" font-size="9" font-family="monospace">0.00s – ${totalSec}s</text>` : ""}
      </svg>
    `;
  }

  function renderAudioSegmentsTable(segments, modelAvailable) {
    const tbody = el("audio-segments-tbody");
    if (!segments || segments.length === 0) {
      tbody.innerHTML = `<tr><td colspan="4" class="empty-cell">No audio segments extracted.</td></tr>`;
      return;
    }

    tbody.innerHTML = segments
      .map((seg) => {
        const start = seg.start_sec !== undefined ? Number(seg.start_sec).toFixed(2) : "—";
        const end = seg.end_sec !== undefined ? Number(seg.end_sec).toFixed(2) : "—";
        const frameRange =
          seg.frame_start !== undefined && seg.frame_start !== null
            ? `${seg.frame_start} – ${seg.frame_end ?? "?"}`
            : "—";
        const segProb = seg.probability ?? seg.score;
        let statusHtml = `<span class="badge badge-muted mono">Extracted (inference disabled)</span>`;
        if (modelAvailable && segProb !== undefined && segProb !== null) {
          const p = Number(segProb);
          const cls = p > 0.65 ? "badge-red" : p < 0.35 ? "badge-green" : "badge-amber";
          const lbl = p > 0.65 ? "ELEVATED" : p < 0.35 ? "REAL" : "UNCERTAIN";
          statusHtml = `<span class="mono">${p.toFixed(4)}</span> <span class="badge ${cls}">${lbl}</span>`;
        }
        return `
          <tr>
            <td class="mono">#${escapeHtml(seg.segment_index ?? 0)}</td>
            <td class="mono">${start} – ${end}</td>
            <td class="mono">${escapeHtml(frameRange)}</td>
            <td>${statusHtml}</td>
          </tr>
        `;
      })
      .join("");
  }

  el("audio-export-json-btn").addEventListener("click", () => {
    if (!state.audioResult) return;
    const payload = state.audioResult.forensic_report || state.audioResult;
    downloadJson(payload, `audio_forensic_report_${state.audioResult.id || "result"}.json`);
  });

  /* -----------------------------------------------------------
   * Shared Demo Trigger
   * ----------------------------------------------------------- */
  async function runDemoInvestigation(mode) {
    if (mode === "video") {
      if (state.videoBusy) return;
      setVideoError("");
      setVideoBusy(true);
      try {
        const result = await submitAndTrack("/api/demo/video", { method: "POST" }, "video");
        renderVideoResult(result);
        loadHistory();
      } catch (err) {
        setVideoError(err.message || "Demo video investigation failed.");
        updateJobUI("video", false);
      } finally {
        setVideoBusy(false);
      }
    } else if (mode === "audio") {
      if (state.audioBusy) return;
      setAudioError("");
      setAudioBusy(true);
      try {
        const result = await submitAndTrack("/api/demo/audio", { method: "POST" }, "audio");
        renderAudioResult(result);
        loadHistory();
      } catch (err) {
        setAudioError(err.message || "Demo audio investigation failed.");
        updateJobUI("audio", false);
      } finally {
        setAudioBusy(false);
      }
    }
  }

  /* -----------------------------------------------------------
   * 4. MODEL PERFORMANCE TAB
   * ----------------------------------------------------------- */
  async function fetchExperimentsSummary() {
    try {
      const data = await fetchJson("/api/experiments");
      const list = Array.isArray(data) ? data : data.experiments || data.items || [];
      state.experiments = list;
      state.latestExperiment = !Array.isArray(data) && data.latest ? data.latest : null;
      return list;
    } catch {
      state.experiments = [];
      state.latestExperiment = null;
      return [];
    }
  }

  async function loadExperimentsList() {
    const select = el("experiment-select");
    const emptyEl = el("performance-empty");
    const contentEl = el("performance-content");

    const list = await fetchExperimentsSummary();
    if (!list || list.length === 0) {
      select.innerHTML = `<option value="">No experiments available</option>`;
      emptyEl.classList.remove("hidden");
      contentEl.classList.add("hidden");
      return;
    }

    select.innerHTML = list
      .map((exp) => {
        const id = exp.id || exp.exp_id || exp.name;
        const label = exp.label || exp.name || id;
        return `<option value="${escapeHtml(id)}">${escapeHtml(label)}</option>`;
      })
      .join("");

    const targetId =
      state.selectedExperimentId && list.some((e) => (e.id || e.exp_id || e.name) === state.selectedExperimentId)
        ? state.selectedExperimentId
        : list[0].id || list[0].exp_id || list[0].name;

    select.value = targetId;
    await loadExperimentDetails(targetId);
  }

  async function loadExperimentDetails(expId) {
    const emptyEl = el("performance-empty");
    const contentEl = el("performance-content");
    if (!expId) {
      emptyEl.classList.remove("hidden");
      contentEl.classList.add("hidden");
      return;
    }

    state.selectedExperimentId = expId;
    try {
      const detail = await fetchJson(`/api/experiments/${encodeURIComponent(expId)}`);
      if (detail.available === false) {
        emptyEl.classList.remove("hidden");
        contentEl.classList.add("hidden");
        return;
      }
      renderExperimentDetails(detail);
    } catch {
      const fallback = state.experiments.find((e) => (e.id || e.exp_id || e.name) === expId);
      if (fallback && (fallback.metrics || fallback.accuracy !== undefined)) {
        renderExperimentDetails(fallback);
      } else {
        emptyEl.classList.remove("hidden");
        contentEl.classList.add("hidden");
      }
    }
  }

  function renderExperimentDetails(detail) {
    el("performance-empty").classList.add("hidden");
    el("performance-content").classList.remove("hidden");

    const metrics = detail.metrics || detail.summary_metrics || {};
    const meta = detail.metadata || detail.experiment_metadata || {};

    el("perf-branch-eyebrow").textContent = `${(detail.branch || meta.branch_name || meta.branch || "MODEL").toUpperCase()} EVALUATION`;
    el("perf-exp-title").textContent = detail.name || detail.exp_id || detail.id || "Experiment";

    const idValid = meta.identity_independent_valid ?? detail.identity_independent_valid ?? metrics.identity_independent_valid;
    const idBadge = el("perf-identity-badge");
    if (idValid === true) {
      idBadge.className = "badge badge-green mono";
      idBadge.textContent = "Identity-Independent Split: VALID";
    } else if (idValid === false) {
      idBadge.className = "badge badge-red mono";
      idBadge.textContent = "Identity Leakage Detected: INVALID";
    } else {
      idBadge.className = "badge badge-amber mono";
      idBadge.textContent = "Split Validation: Not Recorded";
    }

    const kpiDefs = [
      { label: "Accuracy", value: formatMetricPct(metrics.accuracy) },
      { label: "Precision", value: formatMetricPct(metrics.precision) },
      { label: "Recall", value: formatMetricPct(metrics.recall) },
      { label: "F1-Score", value: formatNumber(metrics.f1_score ?? metrics.f1, 4) },
      { label: "Specificity", value: formatMetricPct(metrics.specificity) },
      { label: "ROC-AUC", value: formatNumber(metrics.roc_auc ?? metrics.auc, 4) },
      {
        label: "Latency (ms)",
        value:
          (metrics.avg_latency_ms ?? metrics.latency_ms) !== undefined
            ? `${Number(metrics.avg_latency_ms ?? metrics.latency_ms).toFixed(2)} ms`
            : "N/A",
      },
      {
        label: "Model Size (MB)",
        value:
          (metrics.model_size_mb ?? meta.model_size_mb) !== undefined
            ? `${Number(metrics.model_size_mb ?? meta.model_size_mb).toFixed(2)} MB`
            : "N/A",
      },
    ];

    el("perf-metrics-grid").innerHTML = kpiDefs
      .map(
        (kpi) => `
        <div class="perf-kpi">
          <span class="perf-kpi-label">${escapeHtml(kpi.label)}</span>
          <span class="perf-kpi-value mono">${escapeHtml(kpi.value)}</span>
        </div>
      `
      )
      .join("");

    const metaEntries = [
      ["Dataset Name", meta.dataset_name || detail.dataset_name || "N/A"],
      ["Dataset Version", meta.dataset_version || "N/A"],
      ["Split Strategy", meta.split_strategy || "N/A"],
      ["Normalization Mode", meta.normalization_mode || "N/A"],
      ["Split Counts", meta.split_counts ? JSON.stringify(meta.split_counts) : "N/A"],
      ["Identity Counts", meta.identity_counts ? JSON.stringify(meta.identity_counts) : "N/A"],
      ["Class Distribution", meta.class_distribution ? JSON.stringify(meta.class_distribution) : "N/A"],
      ["Parameters", metrics.parameters !== undefined ? Number(metrics.parameters).toLocaleString() : "N/A"],
      ["Checkpoint Path", meta.checkpoint_path || detail.checkpoint_path || "N/A"],
    ];

    el("perf-metadata-grid").innerHTML = metaEntries
      .map(
        ([k, v]) => `
        <div class="meta-item">
          <dt>${escapeHtml(k)}</dt>
          <dd class="mono">${escapeHtml(v)}</dd>
        </div>
      `
      )
      .join("");

    const plots = detail.plots || [];
    const plotsGrid = el("perf-plots-grid");
    if (plots.length === 0) {
      plotsGrid.innerHTML = `<div class="muted-text">No rendered PNG plots found for this experiment.</div>`;
    } else {
      plotsGrid.innerHTML = plots
        .map((p) => {
          const title = typeof p === "string" ? p.split("/").pop() : p.name || p.filename || "Plot";
          const url = typeof p === "string" ? p : p.url || p.path;
          return `
            <div class="plot-card">
              <div class="plot-card-title mono">${escapeHtml(title)}</div>
              <img src="${escapeHtml(url)}" alt="${escapeHtml(title)}" loading="lazy" />
            </div>
          `;
        })
        .join("");
    }
  }

  el("experiment-select").addEventListener("change", (e) => loadExperimentDetails(e.target.value));
  el("refresh-experiments-btn").addEventListener("click", () => loadExperimentsList());

  /* -----------------------------------------------------------
   * 5. MULTIMODAL STATUS TAB
   * ----------------------------------------------------------- */
  function renderMultimodalTab(norm) {
    if (!norm) return;
    el("mm-schedule-message").textContent = norm.multimodal.message || MILESTONE3_MSG;

    const v = norm.visual;
    const vBadge = el("mm-visual-badge");
    vBadge.className = `badge mono ${v.available ? "badge-green" : "badge-red"}`;
    vBadge.textContent = v.available ? "Active" : "Unavailable";
    el("mm-visual-details").innerHTML = `
      <div class="kv-row"><dt>Architecture</dt><dd class="mono">MobileNetV2</dd></div>
      <div class="kv-row"><dt>Checkpoint Status</dt><dd>${v.available ? "Trained checkpoint available" : "Unavailable"}</dd></div>
      <div class="kv-row"><dt>Checkpoint Path</dt><dd class="mono break-all">${escapeHtml(v.checkpoint_path || "N/A")}</dd></div>
      <div class="kv-row"><dt>File Size</dt><dd class="mono">${v.size_mb !== null ? `${Number(v.size_mb).toFixed(2)} MB` : "—"}</dd></div>
      <div class="kv-row"><dt>Input Contract</dt><dd class="mono">224x224x3 RGB [0.0, 1.0]</dd></div>
      <div class="kv-row"><dt>Note</dt><dd class="muted-text">${escapeHtml(v.note || "—")}</dd></div>
    `;

    const a = norm.audio;
    const aBadge = el("mm-audio-badge");
    aBadge.className = `badge mono ${a.available ? "badge-green" : "badge-muted"}`;
    aBadge.textContent = a.available ? "Active" : "Disabled";
    el("mm-audio-details").innerHTML = `
      <div class="kv-row"><dt>Architecture</dt><dd class="mono">EfficientNetB0_Audio</dd></div>
      <div class="kv-row"><dt>Checkpoint Status</dt><dd>${escapeHtml(a.available ? "Trained checkpoint available" : AUDIO_UNAVAILABLE_MSG)}</dd></div>
      <div class="kv-row"><dt>Checkpoint Path</dt><dd class="mono break-all">${escapeHtml(a.checkpoint_path || "null (not configured)")}</dd></div>
      <div class="kv-row"><dt>File Size</dt><dd class="mono">${a.size_mb !== null ? `${Number(a.size_mb).toFixed(2)} MB` : "—"}</dd></div>
      <div class="kv-row"><dt>Input Contract</dt><dd class="mono">224x224x3 [log_mel, delta, delta2] z-score</dd></div>
      <div class="kv-row"><dt>Note</dt><dd class="muted-text">${escapeHtml(a.message || AUDIO_UNAVAILABLE_MSG)}</dd></div>
    `;
  }

  /* -----------------------------------------------------------
   * Initial Boot
   * ----------------------------------------------------------- */
  loadOverviewData();
})();
