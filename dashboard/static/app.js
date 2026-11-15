const state = { data: null, demo: false, activeJob: null, pollTimer: null };
const $ = (id) => document.getElementById(id);
const views = {
  overview: ["Overview", "Research overview", "Monitor signal quality, compare modalities, and evaluate fusion models."],
  experiments: ["Experiments", "Run an experiment", "Configure and launch a benchmark on the recordings stored locally."],
  signals: ["Signal lab", "Signal processing", "Inspect the expected EEG and fNIRS processing workflow."],
  models: ["Model insights", "Model insights", "Compare baselines and understand the role of multimodal fusion."],
};

function toast(message) {
  const node = $("toast");
  node.textContent = message;
  node.classList.add("show");
  window.clearTimeout(toast.timer);
  toast.timer = window.setTimeout(() => node.classList.remove("show"), 3200);
}

function showView(name) {
  document.querySelectorAll(".nav-item").forEach((item) => item.classList.toggle("active", item.dataset.view === name));
  document.querySelectorAll(".view-panel").forEach((panel) => panel.classList.toggle("active", panel.id === `view-${name}`));
  const info = views[name] || views.overview;
  $("breadcrumbCurrent").textContent = info[0];
  $("pageTitle").innerHTML = `${info[1]}<span>.</span>`;
  $("pageSubtitle").textContent = info[2];
  window.scrollTo({ top: 0, behavior: "smooth" });
}

document.querySelectorAll(".nav-item").forEach((item) => {
  item.addEventListener("click", () => showView(item.dataset.view));
});

function setSourceBanner(source, title, description) {
  const banner = $("sourceBanner");
  banner.classList.remove("source-none", "source-real", "source-demo");
  banner.classList.add(source === "experiment" ? "source-real" : source === "demo" ? "source-demo" : "source-none");
  $("sourceTitle").textContent = title;
  $("sourceDescription").textContent = description;
  $("sourceTag").textContent = source === "experiment" ? "REAL EXPERIMENT" : source === "demo" ? "SYNTHETIC PREVIEW" : "AWAITING DATA";
}

function resetDashboard(message) {
  state.data = null;
  state.demo = false;
  $("kpiHybrid").innerHTML = `—<small>%</small>`;
  $("kpiEeg").innerHTML = `—<small>%</small>`;
  $("kpiFnirs").innerHTML = `—<small>%</small>`;
  $("kpiSubjects").textContent = "—";
  $("kpiHybridSub").textContent = "Waiting for results";
  $("kpiEegSub").textContent = "Single modality";
  $("kpiFnirsSub").textContent = "Single modality";
  $("kpiProtocol").textContent = "No protocol loaded";
  $("protocolName").textContent = "Not available";
  $("protocolFolds").textContent = "—";
  $("protocolFusion").textContent = "—";
  $("protocolSource").textContent = "—";
  $("protocolNote").textContent = message || "Scores will appear here after an experiment is completed.";
  $("chartFootnote").textContent = "No results available. Load data to populate the chart.";
  $("subjectCount").textContent = "0 RECORDS";
  $("subjectTable").innerHTML = `<tr><td colspan="5" class="empty-cell">${escapeHtml(message || "No participant results loaded.")}</td></tr>`;
  drawPerformanceChart(null);
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char]);
}

function selectedModel() {
  return $("modelSelect").value;
}

function renderDashboard(record) {
  state.data = record;
  state.demo = record.source === "demo";
  if (record.source === "demo") {
    setSourceBanner("demo", "Synthetic demonstration preview", "These illustrative scores are fabricated for interface preview only. They are not results from your recordings and must not be used in a report.");
  } else {
    setSourceBanner("experiment", "Real experiment results loaded", `Task: ${record.task_label || record.task}. Results were read from your local outputs/results folder.`);
  }
  updateSelectedModelView();
}

function updateSelectedModelView() {
  const record = state.data;
  if (!record) return;
  const modelName = selectedModel();
  const model = record.summary?.[modelName];
  if (!model) {
    $("kpiHybrid").innerHTML = `—<small>%</small>`;
    $("kpiEeg").innerHTML = `—<small>%</small>`;
    $("kpiFnirs").innerHTML = `—<small>%</small>`;
    drawPerformanceChart(null);
    return;
  }
  const eeg = model.EEG?.accuracy_mean;
  const fnirs = model.fNIRS?.accuracy_mean;
  const hybrid = model.Hybrid?.accuracy_mean;
  const fmt = (number) => Number.isFinite(Number(number)) ? Number(number).toFixed(1) : "—";
  $("kpiHybrid").innerHTML = `${fmt(hybrid)}<small>%</small>`;
  $("kpiEeg").innerHTML = `${fmt(eeg)}<small>%</small>`;
  $("kpiFnirs").innerHTML = `${fmt(fnirs)}<small>%</small>`;
  $("kpiHybridSub").textContent = model.Hybrid?.balanced_accuracy_mean != null ? `Balanced accuracy ${fmt(model.Hybrid.balanced_accuracy_mean)}%` : "Hybrid model";
  $("kpiEegSub").textContent = model.EEG?.macro_f1_mean != null ? `Macro-F1 ${fmt(model.EEG.macro_f1_mean)}%` : "Single modality";
  $("kpiFnirsSub").textContent = model.fNIRS?.macro_f1_mean != null ? `Macro-F1 ${fmt(model.fNIRS.macro_f1_mean)}%` : "Single modality";
  const subjectCount = record.dataset?.n_subjects ?? record.subjects?.length ?? 0;
  $("kpiSubjects").textContent = String(subjectCount);
  $("kpiProtocol").textContent = record.protocol?.name || "Protocol not stated";
  $("protocolName").textContent = record.protocol?.name || "Not available";
  $("protocolFolds").textContent = record.protocol?.outer_folds ?? "—";
  $("protocolFusion").textContent = record.protocol?.stacking || record.protocol?.name || "—";
  $("protocolSource").textContent = state.demo ? "Synthetic preview" : "Local experiment";
  $("protocolNote").textContent = record.protocol?.note || "Review the experiment protocol before interpreting the displayed values.";
  $("chartFootnote").textContent = `${modelName.replaceAll("_", " ")} · Accuracy mean ± standard deviation · ${state.demo ? "synthetic preview" : "saved experiment"}`;
  drawPerformanceChart({
    values: [eeg, fnirs, hybrid].map((v) => Number(v)),
    errors: [model.EEG?.accuracy_std, model.fNIRS?.accuracy_std, model.Hybrid?.accuracy_std].map((v) => Number(v || 0)),
  });
  renderSubjectTable(record, modelName);
}

function renderSubjectTable(record, modelName) {
  const rows = record.subjects || [];
  if (!rows.length) {
    $("subjectCount").textContent = "0 RECORDS";
    const message = record.source === "demo" ? "Synthetic preview has no individual participant records." : "No individual participant metrics in this result file.";
    $("subjectTable").innerHTML = `<tr><td colspan="5" class="empty-cell">${escapeHtml(message)}</td></tr>`;
    return;
  }
  $("subjectCount").textContent = `${rows.length} RECORDS`;
  $("subjectTable").innerHTML = rows.map((row) => {
    const model = row.models?.[modelName];
    const eeg = model?.metrics?.EEG?.accuracy ?? model?.EEG;
    const fnirs = model?.metrics?.fNIRS?.accuracy ?? model?.fNIRS;
    const hybrid = model?.metrics?.Hybrid?.accuracy ?? model?.Hybrid;
    const fmt = (v) => Number.isFinite(Number(v)) ? `${Number(v).toFixed(1)}%` : "—";
    return `<tr><td><span class="subject-pill">${escapeHtml(`SUB-${row.subject}`)}</span></td><td>${escapeHtml(row.n_trials ?? "—")}</td><td class="accuracy-cell">${fmt(eeg)}</td><td class="accuracy-cell">${fmt(fnirs)}</td><td class="accuracy-cell hybrid-cell">${fmt(hybrid)}</td></tr>`;
  }).join("");
}

function drawPerformanceChart(chartData) {
  const canvas = $("performanceChart");
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(300, rect.width || 600);
  const height = 220;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  canvas.style.height = `${height}px`;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);
  const left = 35, right = 12, top = 14, bottom = 34;
  const chartW = width - left - right, chartH = height - top - bottom;
  ctx.font = "9px DM Mono, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let tick = 0; tick <= 100; tick += 20) {
    const y = top + chartH - (tick / 100) * chartH;
    ctx.strokeStyle = "rgba(159,183,211,.12)";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(width - right, y); ctx.stroke();
    ctx.fillStyle = "#6f839e";
    ctx.fillText(String(tick), left - 8, y);
  }
  if (!chartData || !chartData.values.some(Number.isFinite)) {
    ctx.textAlign = "center";
    ctx.fillStyle = "#7589a4";
    ctx.font = "11px DM Sans, sans-serif";
    ctx.fillText("Results will appear here", width / 2, height / 2);
    return;
  }
  const items = ["EEG", "fNIRS", "Hybrid"];
  const colors = ["#63d1d0", "#efa56e", "#9c91f1"];
  const band = chartW / 3;
  const barW = Math.min(48, band * 0.42);
  chartData.values.forEach((value, i) => {
    if (!Number.isFinite(value)) return;
    const clamped = Math.max(0, Math.min(100, value));
    const barH = (clamped / 100) * chartH;
    const x = left + band * i + (band - barW) / 2;
    const y = top + chartH - barH;
    ctx.fillStyle = colors[i];
    ctx.globalAlpha = .88;
    roundedRect(ctx, x, y, barW, barH, 5);
    ctx.fill();
    ctx.globalAlpha = 1;
    const err = Math.min(20, Math.max(0, chartData.errors[i] || 0));
    const errH = (err / 100) * chartH;
    ctx.strokeStyle = colors[i]; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(x + barW / 2, y - errH); ctx.lineTo(x + barW / 2, y + errH); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x + barW / 2 - 5, y - errH); ctx.lineTo(x + barW / 2 + 5, y - errH); ctx.stroke();
    ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    ctx.fillStyle = "#d8e5f2"; ctx.font = "10px DM Mono, monospace";
    ctx.fillText(`${value.toFixed(1)}%`, x + barW / 2, y - errH - 4);
    ctx.textBaseline = "top"; ctx.fillStyle = "#8497b0"; ctx.font = "9px DM Sans, sans-serif";
    ctx.fillText(items[i], x + barW / 2, top + chartH + 10);
  });
}

function roundedRect(ctx, x, y, width, height, radius) {
  const r = Math.min(radius, width / 2, height / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + width, y, x + width, y + height, r);
  ctx.arcTo(x + width, y + height, x, y + height, r);
  ctx.arcTo(x, y + height, x, y, r);
  ctx.arcTo(x, y, x + width, y, r);
  ctx.closePath();
}

async function loadResults() {
  const task = $("taskSelect").value;
  try {
    const response = await fetch(`/api/results?task=${encodeURIComponent(task)}`);
    const record = await response.json();
    if (!response.ok) throw new Error(record.detail || "Could not load results");
    if (record.source === "none") {
      resetDashboard(record.message);
      setSourceBanner("none", "No experiment results loaded", "Run a benchmark using your local recordings, or load the clearly labelled synthetic preview.");
      return;
    }
    renderDashboard(record);
  } catch (error) {
    resetDashboard(error.message);
    setSourceBanner("none", "Could not load saved results", error.message);
  }
}

async function loadHealth() {
  try {
    const response = await fetch("/api/health");
    const health = await response.json();
    const eeg = $("sideEeg"), fnirs = $("sideFnirs"), note = $("sideDataNote"), pulse = $("sidePulse");
    eeg.textContent = health.eeg_available ? "Ready" : "Missing";
    fnirs.textContent = health.fnirs_available ? "Ready" : "Missing";
    eeg.className = health.eeg_available ? "ready" : "missing";
    fnirs.className = health.fnirs_available ? "ready" : "missing";
    pulse.classList.toggle("ready", health.ready_for_real_benchmark);
    pulse.classList.toggle("offline", !health.ready_for_real_benchmark);
    note.textContent = health.ready_for_real_benchmark ? "Local dataset folders detected." : "Place both raw dataset folders in the project root.";
  } catch (error) {
    $("sideDataNote").textContent = "Backend is not responding.";
    $("sidePulse").classList.add("offline");
  }
}

$("taskSelect").addEventListener("change", loadResults);
$("modelSelect").addEventListener("change", updateSelectedModelView);
$("refreshBtn").addEventListener("click", async () => { await loadHealth(); await loadResults(); toast("Dashboard refreshed"); });
$("demoBtn").addEventListener("click", async () => {
  try {
    const response = await fetch("/api/demo");
    const record = await response.json();
    $("taskSelect").value = record.task;
    renderDashboard(record);
    toast("Synthetic preview loaded — not real research data");
  } catch (error) { toast(error.message); }
});

$("benchmarkForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const subjects = $("runSubjects").value.split(",").map((s) => s.trim()).filter(Boolean);
  const body = { task: $("runTask").value, subjects, folds: Number($("runFolds").value) };
  if (!subjects.length) return toast("Enter at least one subject ID");
  if (subjects.some((s) => !/^\d+$/.test(s) || Number(s) < 1 || Number(s) > 29)) return toast("Subject IDs must be between 1 and 29");
  if (new Set(subjects).size !== subjects.length) return toast("Remove duplicate subject IDs");
  const runButton = $("runBtn");
  runButton.disabled = true;
  runButton.textContent = "Starting…";
  $("jobEmpty").classList.add("hidden");
  $("jobProgress").classList.remove("hidden");
  $("jobResult").classList.add("hidden");
  $("jobError").classList.add("hidden");
  $("jobState").textContent = "QUEUED";
  try {
    const response = await fetch("/api/benchmark", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "Could not start benchmark");
    state.activeJob = payload.job_id;
    pollJob(payload.job_id);
    showView("experiments");
  } catch (error) {
    $("jobEmpty").classList.remove("hidden");
    $("jobProgress").classList.add("hidden");
    $("jobState").textContent = "ERROR";
    toast(error.message);
    runButton.disabled = false;
    runButton.textContent = "▶ Run benchmark";
  }
});

function pollJob(jobId) {
  window.clearTimeout(state.pollTimer);
  const poll = async () => {
    try {
      const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
      const job = await response.json();
      if (!response.ok) throw new Error(job.detail || "Could not retrieve job status");
      const total = Math.max(1, job.total || 1);
      const done = Math.min(total, job.progress || 0);
      const percentage = Math.round((done / total) * 100);
      $("jobState").textContent = String(job.status || "RUNNING").toUpperCase();
      $("jobMessage").textContent = job.message || "Working…";
      $("jobPercent").textContent = `${percentage}%`;
      $("progressFill").style.width = `${percentage}%`;
      $("jobStep").textContent = `${done} / ${total} subjects`;
      if (job.status === "completed") {
        $("jobResult").classList.remove("hidden");
        $("jobResultText").textContent = `Saved ${job.result?.artifacts?.json || "experiment results"}.`;
        $("jobState").textContent = "COMPLETED";
        $("runBtn").disabled = false;
        $("runBtn").textContent = "▶ Run benchmark";
        $("taskSelect").value = job.task;
        renderDashboard(job.result);
        await loadHealth();
        toast("Real benchmark completed and results were saved");
        return;
      }
      if (job.status === "failed") {
        $("jobState").textContent = "FAILED";
        $("jobError").textContent = job.message || "Unknown benchmark error";
        $("jobError").classList.remove("hidden");
        $("runBtn").disabled = false;
        $("runBtn").textContent = "▶ Run benchmark";
        toast(job.message || "Benchmark failed");
        return;
      }
      state.pollTimer = window.setTimeout(poll, 1200);
    } catch (error) {
      $("jobState").textContent = "CONNECTION ERROR";
      $("jobError").textContent = error.message;
      $("jobError").classList.remove("hidden");
      $("runBtn").disabled = false;
      $("runBtn").textContent = "▶ Run benchmark";
    }
  };
  poll();
}

$("viewResultBtn").addEventListener("click", () => showView("overview"));
window.addEventListener("resize", () => { if (state.data) updateSelectedModelView(); });

(async function init() {
  await loadHealth();
  await loadResults();
})();
