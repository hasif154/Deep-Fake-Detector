(() => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const browseBtn = document.getElementById("browse-btn");
  const clearFileBtn = document.getElementById("clear-file-btn");
  const dropzonePrompt = document.getElementById("dropzone-prompt");
  const previewWrapper = document.getElementById("preview-wrapper");
  const imagePreview = document.getElementById("image-preview");
  const videoPreview = document.getElementById("video-preview");
  const selectedFilename = document.getElementById("selected-filename");
  const analyzeBtn = document.getElementById("analyze-btn");
  const analyzeSpinner = document.getElementById("analyze-spinner");
  const errorBanner = document.getElementById("error-banner");

  const resultsEmpty = document.getElementById("results-empty");
  const resultsContent = document.getElementById("results-content");
  const verdictHero = document.getElementById("verdict-hero");
  const verdictBadge = document.getElementById("verdict-badge");
  const metaType = document.getElementById("meta-type");
  const metaFaces = document.getElementById("meta-faces");
  const gaugeFill = document.getElementById("gauge-fill");
  const confidenceVal = document.getElementById("confidence-val");
  const fusedProbVal = document.getElementById("fused-prob-val");
  const modelBars = document.getElementById("model-bars");
  const videoPanel = document.getElementById("video-panel");
  const videoAggBadge = document.getElementById("video-agg-badge");
  const videoKpis = document.getElementById("video-kpis");
  const timelineChart = document.getElementById("timeline-chart");
  const forensicReason = document.getElementById("forensic-reason");
  const forensicDisclaimer = document.getElementById("forensic-disclaimer");
  const downloadJsonBtn = document.getElementById("download-json-btn");

  let selectedFile = null;
  let lastResult = null;
  let previewObjectUrl = null;

  const VIDEO_EXTS = [".mp4", ".avi", ".mov", ".mkv", ".webm"];

  // Tab switching
  document.querySelectorAll(".nav-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".nav-tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      document.getElementById(`tab-${tab.dataset.tab}`).classList.add("active");

      if (tab.dataset.tab === "history") loadHistory();
      if (tab.dataset.tab === "metrics") loadMetrics();
    });
  });

  // Health Check
  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      const statusText = document.getElementById("status-text");
      if (data.status === "ok") {
        statusText.textContent = "Engine Online (MobileNetV2 + EfficientNetB0)";
      }
    } catch {
      document.getElementById("status-text").textContent = "Backend Offline";
    }
  }

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.classList.add("hidden");
  }

  function setSelectedFile(file) {
    clearError();
    selectedFile = file;
    if (!file) {
      dropzonePrompt.classList.remove("hidden");
      previewWrapper.classList.add("hidden");
      analyzeBtn.disabled = true;
      return;
    }

    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
      previewObjectUrl = null;
    }

    const ext = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
    previewObjectUrl = URL.createObjectURL(file);

    dropzonePrompt.classList.add("hidden");
    previewWrapper.classList.remove("hidden");
    selectedFilename.textContent = `${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;

    if (VIDEO_EXTS.includes(ext)) {
      imagePreview.classList.add("hidden");
      videoPreview.classList.remove("hidden");
      videoPreview.src = previewObjectUrl;
    } else {
      videoPreview.classList.add("hidden");
      imagePreview.classList.remove("hidden");
      imagePreview.src = previewObjectUrl;
    }
    analyzeBtn.disabled = false;
  }

  browseBtn.addEventListener("click", () => fileInput.click());
  clearFileBtn.addEventListener("click", () => {
    fileInput.value = "";
    setSelectedFile(null);
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files.length > 0) setSelectedFile(e.target.files[0]);
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });

  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) setSelectedFile(e.dataTransfer.files[0]);
  });

  function setLoading(isLoading) {
    analyzeBtn.disabled = isLoading || !selectedFile;
    analyzeSpinner.classList.toggle("hidden", !isLoading);
    document.querySelectorAll("[data-sample]").forEach((b) => (b.disabled = isLoading));
  }

  analyzeBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    clearError();
    setLoading(true);
    try {
      const formData = new FormData();
      formData.append("file", selectedFile);
      const res = await fetch("/api/predict", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Prediction failed");
      renderResult(data);
    } catch (err) {
      showError(err.message);
    } finally {
      setLoading(false);
    }
  });

  document.querySelectorAll("[data-sample]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      clearError();
      setLoading(true);
      try {
        const res = await fetch(`/api/sample/${btn.dataset.sample}`, { method: "POST" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Sample prediction failed");
        renderResult(data);
      } catch (err) {
        showError(err.message);
      } finally {
        setLoading(false);
      }
    });
  });

  function renderResult(data) {
    lastResult = data;
    resultsEmpty.classList.add("hidden");
    resultsContent.classList.remove("hidden");

    // If annotated preview is returned for an image, show it in preview box
    if (data.annotated_preview) {
      dropzonePrompt.classList.add("hidden");
      previewWrapper.classList.remove("hidden");
      videoPreview.classList.add("hidden");
      imagePreview.classList.remove("hidden");
      imagePreview.src = data.annotated_preview;
      selectedFilename.textContent = data.filename || "Sample Image";
    }

    const verdict = data.verdict || "UNCERTAIN / NEEDS REVIEW";
    verdictHero.classList.remove("verdict-real", "verdict-fake", "verdict-uncertain");

    let strokeColor = "#f59e0b";
    if (verdict === "REAL") {
      verdictHero.classList.add("verdict-real");
      strokeColor = "#10b981";
    } else if (verdict === "DEEPFAKE") {
      verdictHero.classList.add("verdict-fake");
      strokeColor = "#ef4444";
    } else {
      verdictHero.classList.add("verdict-uncertain");
    }

    verdictBadge.textContent = verdict;
    metaType.textContent = (data.input_type || "media").toUpperCase();

    const facesCount =
      data.input_type === "video"
        ? data.video_metadata?.analyzed_faces ?? 0
        : data.face_detected
        ? 1
        : 0;
    metaFaces.textContent = `${facesCount} face frame(s) analyzed`;

    // Confidence Gauge
    const conf = Math.max(0, Math.min(100, Number(data.confidence || 0)));
    const circumference = 314.16;
    gaugeFill.style.strokeDashoffset = circumference - (conf / 100) * circumference;
    gaugeFill.style.stroke = strokeColor;
    confidenceVal.textContent = `${conf.toFixed(1)}%`;

    const fused = Number(data.fused_probability || 0);
    fusedProbVal.textContent = fused.toFixed(4);

    // Per-model probability bars
    modelBars.innerHTML = "";
    const probs = data.model_probabilities || {};
    const entries = Object.entries(probs);
    if (entries.length === 0) {
      modelBars.innerHTML = `<div class="mono" style="font-size:0.82rem;color:#94a3b8;">No model predictions (no face detected).</div>`;
    } else {
      entries.forEach(([name, prob]) => {
        const pct = (Number(prob) * 100).toFixed(1);
        const row = document.createElement("div");
        row.className = "model-bar-row";
        row.innerHTML = `
          <div class="model-bar-label mono">
            <span>${name}</span>
            <span>${Number(prob).toFixed(4)} (${pct}%)</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width:${pct}%"></div>
          </div>
        `;
        modelBars.appendChild(row);
      });
    }

    // Video panel
    if (data.input_type === "video" && data.video_metadata) {
      videoPanel.classList.remove("hidden");
      const meta = data.video_metadata;
      const agg = data.aggregation || {};
      videoAggBadge.textContent = agg.aggregation_method || "top_k_suspicious";

      videoKpis.innerHTML = `
        <div class="kpi-box"><div class="kpi-val mono">${meta.total_frames ?? 0}</div><div class="kpi-lbl">Total Frames</div></div>
        <div class="kpi-box"><div class="kpi-val mono">${meta.sampled_frames ?? 0}</div><div class="kpi-lbl">Sampled</div></div>
        <div class="kpi-box"><div class="kpi-val mono">${meta.analyzed_faces ?? 0}</div><div class="kpi-lbl">Faces Found</div></div>
        <div class="kpi-box"><div class="kpi-val mono">${Number(agg.max_fused_probability || 0).toFixed(3)}</div><div class="kpi-lbl">Peak Suspicion</div></div>
      `;

      renderTimeline(data.frame_predictions || []);
    } else {
      videoPanel.classList.add("hidden");
    }

    forensicReason.textContent = data.reason || "";
    forensicDisclaimer.textContent = data.disclaimer || "";
  }

  function renderTimeline(frames) {
    const valid = frames.filter((f) => f.face_detected && f.fused_probability !== null);
    if (valid.length === 0) {
      timelineChart.innerHTML = `<div class="mono" style="font-size:0.78rem;color:#94a3b8;padding:28px;text-align:center;">No faces detected in sampled video frames.</div>`;
      return;
    }

    const w = 560;
    const h = 100;
    const pad = 10;
    const stepX = valid.length > 1 ? (w - pad * 2) / (valid.length - 1) : 0;

    const points = valid
      .map((f, idx) => {
        const x = pad + idx * stepX;
        const y = h - pad - Number(f.fused_probability) * (h - pad * 2);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

    const circles = valid
      .map((f, idx) => {
        const x = pad + idx * stepX;
        const p = Number(f.fused_probability);
        const y = h - pad - p * (h - pad * 2);
        const c = p > 0.65 ? "#ef4444" : p < 0.35 ? "#10b981" : "#f59e0b";
        return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.5" fill="${c}"><title>${f.timestamp_str} — Prob: ${p.toFixed(3)}</title></circle>`;
      })
      .join("");

    timelineChart.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:105px;display:block;">
        <line x1="${pad}" y1="${(h - pad - 0.65 * (h - pad * 2)).toFixed(1)}" x2="${w - pad}" y2="${(h - pad - 0.65 * (h - pad * 2)).toFixed(1)}" stroke="rgba(239,68,68,0.35)" stroke-dasharray="4 4"/>
        <line x1="${pad}" y1="${(h - pad - 0.35 * (h - pad * 2)).toFixed(1)}" x2="${w - pad}" y2="${(h - pad - 0.35 * (h - pad * 2)).toFixed(1)}" stroke="rgba(16,185,129,0.35)" stroke-dasharray="4 4"/>
        <polyline fill="none" stroke="#06b6d4" stroke-width="2" points="${points}" />
        ${circles}
      </svg>
    `;
  }

  downloadJsonBtn.addEventListener("click", () => {
    if (!lastResult) return;
    const exportObj = { ...lastResult };
    delete exportObj.annotated_preview;
    const blob = new Blob([JSON.stringify(exportObj, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `forensic_report_${lastResult.id || "result"}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  // History Tab
  async function loadHistory() {
    const tbody = document.getElementById("history-tbody");
    try {
      const res = await fetch("/api/history");
      const data = await res.json();
      const items = data.items || [];
      if (items.length === 0) {
        tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">No scans recorded yet.</td></tr>`;
        return;
      }
      tbody.innerHTML = items
        .map((item) => {
          const v = item.verdict || "UNCERTAIN";
          const cls = v === "REAL" ? "pill-real" : v === "DEEPFAKE" ? "pill-fake" : "pill-uncertain";
          return `
            <tr>
              <td class="mono">${item.analyzed_at || "-"}</td>
              <td>${item.filename || "-"}</td>
              <td class="mono">${(item.input_type || "-").toUpperCase()}</td>
              <td><span class="badge ${cls}">${v}</span></td>
              <td class="mono">${Number(item.fused_probability || 0).toFixed(4)}</td>
              <td class="mono">${Number(item.confidence || 0).toFixed(1)}%</td>
            </tr>
          `;
        })
        .join("");
    } catch {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">Failed to load history.</td></tr>`;
    }
  }

  document.getElementById("clear-history-btn").addEventListener("click", async () => {
    await fetch("/api/history/clear", { method: "POST" });
    loadHistory();
  });

  // Metrics Tab
  async function loadMetrics() {
    const summaryEl = document.getElementById("training-summary");
    const badgeEl = document.getElementById("metrics-status-badge");
    const plotsCard = document.getElementById("plots-card");
    const plotsGrid = document.getElementById("plots-grid");

    try {
      const res = await fetch("/api/metrics");
      const data = await res.json();
      const hist = data.training_history || [];

      if (hist.length <= 1) {
        badgeEl.textContent = "Smoke Run Only";
        summaryEl.innerHTML = `
          <p style="margin-bottom:10px;">Only <strong>${hist.length}</strong> training epoch found in <code>outputs/logs/training_history.csv</code>. Train on a full dataset with <code>python main.py train</code> to populate full evaluation &amp; benchmark metrics.</p>
        `;
      } else {
        badgeEl.textContent = `${hist.length} Epochs Logged`;
        const last = hist[hist.length - 1];
        summaryEl.innerHTML = `
          <div class="kpi-strip">
            <div class="kpi-box"><div class="kpi-val mono">${hist.length}</div><div class="kpi-lbl">Epochs</div></div>
            <div class="kpi-box"><div class="kpi-val mono">${Number(last.accuracy || 0).toFixed(3)}</div><div class="kpi-lbl">Train Acc</div></div>
            <div class="kpi-box"><div class="kpi-val mono">${Number(last.auc || 0).toFixed(3)}</div><div class="kpi-lbl">Train AUC</div></div>
          </div>
        `;
      }

      const plots = data.plots || [];
      if (plots.length > 0) {
        plotsCard.classList.remove("hidden");
        plotsGrid.innerHTML = plots
          .map(
            (p) => `
          <div class="plot-item">
            <div class="mono" style="font-size:0.8rem;">${p.name}</div>
            <img src="${p.url}" alt="${p.name}" />
          </div>`
          )
          .join("");
      } else {
        plotsCard.classList.add("hidden");
      }
    } catch {
      summaryEl.textContent = "Could not load training metrics.";
    }
  }

  checkHealth();
})();
