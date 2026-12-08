const state = {
  commodity: "tomato",
  mandi: "Karnataka",
  selectedSample: null,
  economics: null,
  datasets: null,
  webcamStream: null,
};

const PLOTLY_CFG = { responsive: true, displayModeBar: false };

const gradePill = (g) => {
  const cls = g === "Grade A" ? "pill-a" : g === "Grade B" ? "pill-b" : g === "Grade C" ? "pill-c" : "pill-d";
  return `<span class="pill ${cls}">${g}</span>`;
};

const getRefMm = () => {
  const chk = document.getElementById("coinCheck");
  const inp = document.getElementById("coinMm");
  return chk.checked ? parseFloat(inp.value || "23") : null;
};

/* ---------- Navigation & Commodity Controls ---------- */
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    const target = document.getElementById(btn.dataset.tab);
    target.classList.add("active");

    if (btn.dataset.tab === "tab-forecast") loadForecast();
    if (btn.dataset.tab === "tab-economics") loadEconomics();
    if (btn.dataset.tab === "tab-datasets") loadDatasets();

    setTimeout(() => {
      target.querySelectorAll(".chart-box").forEach((el) => {
        if (el.data) Plotly.Plots.resize(el);
      });
    }, 60);
  });
});

document.querySelectorAll(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.commodity = btn.dataset.commodity;
    state.selectedSample = null;
    document.getElementById("activeCommLabel").textContent =
      state.commodity.charAt(0).toUpperCase() + state.commodity.slice(1);
    loadSamples(true);
    loadForecast();
  });
});

document.getElementById("coinCheck").addEventListener("change", (e) => {
  document.getElementById("coinMm").disabled = !e.target.checked;
  if (state.selectedSample) gradeSample(state.selectedSample);
});

/* ---------- Tab 1: Samples, Upload, Webcam & Grading ---------- */
async function loadSamples(autoRunFirst = false) {
  const strip = document.getElementById("sampleFilmstrip");
  strip.innerHTML = "<div style='color:var(--muted);font-size:0.82rem;'>Loading local samples...</div>";
  const res = await fetch(`/api/samples/${state.commodity}`);
  const data = await res.json();
  strip.innerHTML = "";
  (data.samples || []).forEach((s, idx) => {
    const div = document.createElement("div");
    div.className = "sample-thumb";
    div.dataset.filename = s.filename;
    div.title = s.filename;
    const labelText = s.label || `Sample #${idx + 1}`;
    div.innerHTML = `<img src="${s.url}" alt="${labelText}" loading="lazy" /><span>${labelText}</span>`;
    div.addEventListener("click", () => gradeSample(s.filename));
    strip.appendChild(div);
    if (autoRunFirst && idx === 0) gradeSample(s.filename);
  });
}

async function gradeSample(filename) {
  state.selectedSample = filename;
  document.querySelectorAll("#sampleFilmstrip .sample-thumb").forEach((el) => {
    el.classList.toggle("selected", el.dataset.filename === filename);
  });
  setSpinner(true);
  try {
    const params = new URLSearchParams({ commodity: state.commodity, filename, mandi: state.mandi });
    const refMm = getRefMm();
    if (refMm) params.set("reference_diameter_mm", String(refMm));
    const res = await fetch(`/api/grade_sample?${params.toString()}`, { method: "POST" });
    if (!res.ok) throw new Error(await res.text());
    renderGradingResult(await res.json());
  } catch (err) {
    console.error(err);
  } finally {
    setSpinner(false);
  }
}

async function gradeUploadedFile(file) {
  state.selectedSample = null;
  document.querySelectorAll("#sampleFilmstrip .sample-thumb").forEach((el) => el.classList.remove("selected"));
  setSpinner(true);
  try {
    const params = new URLSearchParams({ commodity: state.commodity, mandi: state.mandi });
    const refMm = getRefMm();
    if (refMm) params.set("reference_diameter_mm", String(refMm));
    const formData = new FormData();
    formData.append("file", file);
    const res = await fetch(`/grade_image?${params.toString()}`, { method: "POST", body: formData });
    if (!res.ok) throw new Error(await res.text());
    renderGradingResult(await res.json());
  } catch (err) {
    console.error(err);
  } finally {
    setSpinner(false);
  }
}

function setSpinner(show) {
  document.getElementById("gradingSpinner").classList.toggle("show", show);
}

function renderGradingResult(data) {
  const isOnion = data.commodity === "onion";
  const commTitle = isOnion ? "Onion" : "Tomato";
  const val = data.validation || { is_valid: true, message: "" };
  const banner = document.getElementById("overrideBanner");
  banner.style.display = "flex";

  document.getElementById("origImg").src = `data:image/jpeg;base64,${data.original_image_b64}`;
  document.getElementById("annImg").src = `data:image/jpeg;base64,${data.annotated_image_b64}`;

  // Handle Not a Tomato / Not an Onion rejection cleanly!
  if (!val.is_valid) {
    banner.className = "banner banner-danger";
    banner.innerHTML = `
      <strong>✖ NOT A ${commTitle.toUpperCase()} — ${val.message}</strong>
      <span>Please upload a clear ${commTitle.toLowerCase()} image or switch the commodity toggle in the top right.</span>
    `;
    document.getElementById("kpiCount").textContent = `0 ${commTitle}s`;
    document.getElementById("kpiBackend").textContent = "Commodity Validation Gate: Rejected";
    document.getElementById("kpiBasePrice").textContent = `₹${data.forecast_summary.current_modal_price_kg.toFixed(2)} / kg`;
    document.getElementById("kpi7dOut").textContent = "Not graded (invalid commodity)";
    document.getElementById("kpiQaPrice").textContent = "—";
    document.getElementById("kpiMultSub").textContent = `Uploaded image is not ${isOnion ? "an onion" : "a tomato"}`;
    document.getElementById("kpiRiskVal").textContent = "N/A";
    document.getElementById("kpiRiskSub").textContent = "Validation failed";
    document.getElementById("itemsThead").innerHTML = "";
    document.getElementById("itemsTbody").innerHTML = `<tr><td colspan="7" style="text-align:center;color:#991b1b;font-weight:600;padding:1.1rem;">${val.message}</td></tr>`;
    return;
  }

  const rec = data.recommendation;
  const gs = data.grading_summary;
  const meta = data.detection_meta;

  if (rec.override_triggered) {
    banner.className = "banner banner-danger";
    banner.innerHTML = `
      <strong>⚠ PERISHABILITY OVERRIDE ACTIVE — ${rec.action}</strong>
      <span>${rec.override_reason}</span>
      <span>Karnataka 7-day trend: ${rec.market_trend} (${rec.expected_7d_change_pct >= 0 ? "+" : ""}${rec.expected_7d_change_pct}%), overriding base advice (<em>${rec.base_action}</em>).</span>
    `;
  } else {
    banner.className = "banner banner-safe";
    banner.innerHTML = `
      <strong>✓ RECOMMENDED ACTION: ${rec.action}</strong>
      <span>${rec.override_reason} · Karnataka 7-day outlook: ${rec.market_trend} (${rec.expected_7d_change_pct >= 0 ? "+" : ""}${rec.expected_7d_change_pct}%).</span>
    `;
  }

  document.getElementById("kpiCount").textContent = `${gs.total_items} ${isOnion ? "Onions" : "Tomatoes"}`;
  document.getElementById("kpiBackend").textContent = meta.backend;
  document.getElementById("kpiBasePrice").textContent = `₹${rec.base_modal_price_kg.toFixed(2)} / kg`;
  document.getElementById("kpi7dOut").textContent =
    `7-Day Forecast: ₹${data.forecast_summary.forecast_7d_price_kg.toFixed(2)}/kg (${rec.expected_7d_change_pct >= 0 ? "+" : ""}${rec.expected_7d_change_pct}%)`;
  document.getElementById("kpiQaPrice").textContent = `₹${rec.quality_adjusted_price_kg.toFixed(2)} / kg`;
  document.getElementById("kpiMultSub").textContent =
    `Batch Multiplier: ${(rec.avg_grade_multiplier * 100).toFixed(1)}% · Dominant: ${gs.summary_grade}`;

  if (isOnion) {
    document.getElementById("kpiRiskLabel").textContent = "Rot / Sprouting Rate";
    document.getElementById("kpiRiskVal").textContent = `${gs.rot_or_sprout_pct.toFixed(1)}%`;
    document.getElementById("kpiRiskSub").textContent = `Avg Diameter: ${gs.avg_diameter_mm.toFixed(1)} mm (Override ≥ 5%)`;
  } else {
    document.getElementById("kpiRiskLabel").textContent = "Rotten / Ripe Share";
    document.getElementById("kpiRiskVal").textContent = `${gs.rotten_pct.toFixed(1)}% / ${gs.ripe_pct.toFixed(1)}%`;
    document.getElementById("kpiRiskSub").textContent = `Avg Diameter: ${gs.avg_diameter_mm.toFixed(1)} mm (Override: Rot >3% or Ripe >60%)`;
  }

  const thead = document.getElementById("itemsThead");
  const tbody = document.getElementById("itemsTbody");
  if (isOnion) {
    thead.innerHTML = "<tr><th>#</th><th>Final Grade</th><th>Model Class</th><th>Confidence</th><th>Diameter (mm)</th><th>HSV Surface Check</th><th>Price Multiplier</th></tr>";
    tbody.innerHTML = data.items
      .map(
        (it) => `<tr>
          <td>#${it.item_id}</td>
          <td>${gradePill(it.grade)}</td>
          <td>${it.model_class}</td>
          <td>${(it.model_confidence * 100).toFixed(1)}%</td>
          <td>${it.max_diameter.toFixed(1)} mm</td>
          <td>${it.hsv_note}</td>
          <td><strong>${Math.round(it.price_multiplier * 100)}%</strong></td>
        </tr>`
      )
      .join("");
  } else {
    thead.innerHTML = "<tr><th>#</th><th>Final Grade</th><th>Ripeness Class</th><th>Confidence</th><th>Diameter (mm)</th><th>Commercial Tier</th><th>Price Multiplier</th></tr>";
    tbody.innerHTML = data.items
      .map(
        (it) => `<tr>
          <td>#${it.item_id}</td>
          <td>${gradePill(it.grade)}</td>
          <td><code>${it.ripeness_class}</code></td>
          <td>${(it.model_confidence * 100).toFixed(1)}%</td>
          <td>${it.max_diameter.toFixed(1)} mm</td>
          <td>${it.tier_note}</td>
          <td><strong>${Math.round(it.price_multiplier * 100)}%</strong></td>
        </tr>`
      )
      .join("");
  }
}

/* Dropzone & Webcam */
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
document.getElementById("browseBtn").addEventListener("click", (e) => {
  e.stopPropagation();
  fileInput.click();
});
dropzone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files[0]) gradeUploadedFile(fileInput.files[0]);
});
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) gradeUploadedFile(e.dataTransfer.files[0]);
});

document.getElementById("webcamBtn").addEventListener("click", async () => {
  const box = document.getElementById("webcamBox");
  box.style.display = "block";
  try {
    state.webcamStream = await navigator.mediaDevices.getUserMedia({ video: true });
    document.getElementById("webcamVideo").srcObject = state.webcamStream;
  } catch (err) {
    alert("Unable to access webcam: " + err.message);
    box.style.display = "none";
  }
});

document.getElementById("closeCamBtn").addEventListener("click", () => {
  if (state.webcamStream) state.webcamStream.getTracks().forEach((t) => t.stop());
  state.webcamStream = null;
  document.getElementById("webcamBox").style.display = "none";
});

document.getElementById("snapBtn").addEventListener("click", () => {
  const video = document.getElementById("webcamVideo");
  const canvas = document.getElementById("webcamCanvas");
  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  canvas.toBlob((blob) => {
    if (blob) gradeUploadedFile(new File([blob], "webcam_capture.jpg", { type: "image/jpeg" }));
  }, "image/jpeg", 0.9);
});

/* ---------- Tab 2: 14-Day Karnataka Forecast ---------- */
async function loadForecast() {
  const res = await fetch(`/market_trends?commodity=${state.commodity}&mandi=${encodeURIComponent(state.mandi)}&horizon_days=14`);
  const d = await res.json();
  const commTitle = d.commodity.charAt(0).toUpperCase() + d.commodity.slice(1);

  document.getElementById("fcCurrent").textContent = `₹${d.current_modal_price_kg.toFixed(2)} / kg`;
  document.getElementById("fcAsOf").textContent = `Latest observation: ${d.last_observed_date}`;
  document.getElementById("fc7d").textContent = `₹${d.forecast_7d_price_kg.toFixed(2)} / kg`;
  document.getElementById("fc7dPct").textContent = `7-Day Change: ${d.expected_7d_change_pct >= 0 ? "+" : ""}${d.expected_7d_change_pct}%`;
  document.getElementById("fc14d").textContent = `₹${d.forecast_14d_price_kg.toFixed(2)} / kg`;
  document.getElementById("fcTrend").textContent = d.market_trend;
  document.getElementById("fcChartTitle").textContent = `Karnataka ${commTitle} — 30-Day Observed + 14-Day Wholesale Forecast (₹/kg)`;

  const adv = document.getElementById("fcAdvisory");
  if (d.expected_7d_change_pct >= 3.0) {
    adv.className = "banner banner-safe";
    adv.innerHTML = `<strong>Cold-Storage Market Signal (Karnataka): BULLISH (${d.expected_7d_change_pct >= 0 ? "+" : ""}${d.expected_7d_change_pct}%)</strong><span>Healthy batches (Onion rot/sprout &lt; 5%; Tomato rotten &le; 3% &amp; ripe &le; 60%) qualify for HOLD IN COLD STORAGE.</span>`;
  } else if (d.expected_7d_change_pct <= -3.0) {
    adv.className = "banner banner-danger";
    adv.innerHTML = `<strong>Cold-Storage Market Signal (Karnataka): BEARISH (${d.expected_7d_change_pct}%)</strong><span>Recommended to SELL NOW to avoid downward wholesale price movement.</span>`;
  } else {
    adv.className = "banner banner-info";
    adv.innerHTML = `<strong>Cold-Storage Market Signal (Karnataka): STABLE (${d.expected_7d_change_pct >= 0 ? "+" : ""}${d.expected_7d_change_pct}%)</strong><span>Dispatch steadily based on batch freshness and mandi logistics.</span>`;
  }

  const hDates = d.history.map((r) => r.date);
  const hPrices = d.history.map((r) => r.price_kg);
  const fDates = d.forecast.map((r) => r.date);
  const fPrices = d.forecast.map((r) => r.price_kg);
  const fUpper = d.forecast.map((r) => r.upper_kg);
  const fLower = d.forecast.map((r) => r.lower_kg);

  Plotly.newPlot(
    "forecastChart",
    [
      { x: hDates, y: hPrices, mode: "lines+markers", name: "30-Day Observed (₹/kg)", line: { color: "#1e3a5f", width: 2.6, shape: "spline" }, marker: { size: 4 } },
      { x: fDates, y: fPrices, mode: "lines+markers", name: "14-Day Forecast (₹/kg)", line: { color: "#c2410c", width: 2.8, dash: "dash", shape: "spline" }, marker: { size: 5 } },
      {
        x: [...fDates, ...fDates.slice().reverse()],
        y: [...fUpper, ...fLower.slice().reverse()],
        fill: "toself",
        fillcolor: "rgba(194, 65, 12, 0.12)",
        line: { color: "transparent" },
        name: "80% Confidence Band",
      },
    ],
    {
      template: "plotly_white",
      font: { family: "Inter, sans-serif", color: "#334155" },
      margin: { l: 55, r: 25, t: 18, b: 80 },
      yaxis: { title: "Wholesale Modal Price (₹ / kg)", gridcolor: "#eef2f6" },
      xaxis: { gridcolor: "#eef2f6" },
      legend: { orientation: "h", y: -0.22, x: 0.5, xanchor: "center" },
      hovermode: "x unified",
    },
    PLOTLY_CFG
  );
}

/* ---------- Tab 3: 10-Year Weather & Price Analytics ---------- */
async function loadEconomics() {
  if (!state.economics) {
    const res = await fetch("/api/economics");
    state.economics = await res.json();
  }
  const d = state.economics;

  Plotly.newPlot(
    "ecoPriceChart",
    [
      { x: d.weekly.Tomato.map((r) => r.week_end), y: d.weekly.Tomato.map((r) => r.modal_price_mean), mode: "lines", name: "Tomato (₹/qtl)", line: { color: "#c2410c", width: 2.0 } },
      { x: d.weekly.Onion.map((r) => r.week_end), y: d.weekly.Onion.map((r) => r.modal_price_mean), mode: "lines", name: "Onion (₹/qtl)", line: { color: "#1e3a5f", width: 2.0 } },
    ],
    {
      template: "plotly_white",
      font: { family: "Inter, sans-serif", color: "#334155" },
      margin: { l: 60, r: 25, t: 18, b: 75 },
      yaxis: { title: "Weekly Modal Price (₹ / qtl)", gridcolor: "#eef2f6" },
      xaxis: { gridcolor: "#eef2f6" },
      shapes: [{ type: "line", x0: "2025-01-01", x1: "2025-01-01", y0: 0, y1: 1, yref: "paper", line: { color: "#475569", dash: "dash", width: 1.5 } }],
      legend: { orientation: "h", y: -0.22, x: 0.5, xanchor: "center" },
      hovermode: "x unified",
    },
    PLOTLY_CFG
  );

  renderSpearmanChart();

  const wt = d.weather_timeline || [];
  Plotly.newPlot(
    "ecoWeatherChart",
    [
      { x: wt.map((r) => r.week_end), y: wt.map((r) => r.rainfall_zscore), type: "bar", name: "Rainfall Z-Score", marker: { color: "rgba(21, 128, 61, 0.55)" } },
      { x: wt.map((r) => r.week_end), y: wt.map((r) => r.temp_max_zscore), mode: "lines", name: "Max Temp Z-Score", line: { color: "#c2410c", width: 1.6 } },
    ],
    {
      template: "plotly_white",
      font: { family: "Inter, sans-serif", color: "#334155" },
      margin: { l: 55, r: 20, t: 18, b: 80 },
      yaxis: { title: "Weather Anomaly (Z-Score)", gridcolor: "#eef2f6" },
      xaxis: { gridcolor: "#eef2f6" },
      shapes: [{ type: "line", x0: 0, x1: 1, xref: "paper", y0: 1.0, y1: 1.0, line: { color: "#dc2626", dash: "dot", width: 1.4 } }],
      legend: { orientation: "h", y: -0.25, x: 0.5, xanchor: "center" },
      hovermode: "x unified",
    },
    PLOTLY_CFG
  );

  const shockRows = d.shock_vs_normal.filter((r) => r.outcome_metric === "Price +4 Weeks (Rs/qtl)");
  document.getElementById("shockTbody").innerHTML = shockRows
    .map(
      (r) => `<tr>
        <td><strong>${r.commodity}</strong></td>
        <td>${r.shock_definition.split("(")[0].trim()}</td>
        <td>+4 Weeks</td>
        <td>₹${r.shock_mean.toFixed(0)}</td>
        <td>₹${r.normal_mean.toFixed(0)}</td>
        <td><strong>${r.pct_diff_vs_normal >= 0 ? "+" : ""}${r.pct_diff_vs_normal.toFixed(1)}%</strong></td>
        <td>${r.mannwhitney_p.toFixed(4)}${r.significant_5pct ? " ★" : ""}</td>
      </tr>`
    )
    .join("");

  document.getElementById("metricsTbody").innerHTML = d.forecast_metrics
    .map(
      (r) => `<tr>
        <td><strong>${r.commodity}</strong></td>
        <td>${r.feature_set}</td>
        <td>${r.model_name}</td>
        <td>₹${r.rmse.toFixed(1)}</td>
        <td>${r.mape_pct.toFixed(2)}%</td>
        <td>${r.r2.toFixed(3)}</td>
      </tr>`
    )
    .join("");
}

function renderSpearmanChart() {
  if (!state.economics) return;
  const target = document.getElementById("spearmanOutcome").value;
  const rows = state.economics.spearman.filter((r) => r.outcome_col === target);
  const tomTemp = rows.filter((r) => r.commodity === "Tomato" && r.weather_col === "temp_max_anomaly_c");
  const oniRain = rows.filter((r) => r.commodity === "Onion" && r.weather_col === "rainfall_anomaly_mm");

  Plotly.newPlot(
    "ecoSpearmanChart",
    [
      { x: tomTemp.map((r) => `${r.lag_weeks}w`), y: tomTemp.map((r) => r.spearman_rho), type: "bar", name: "Tomato ← Heat Anomaly", marker: { color: "#c2410c" } },
      { x: oniRain.map((r) => `${r.lag_weeks}w`), y: oniRain.map((r) => r.spearman_rho), type: "bar", name: "Onion ← Rain Anomaly", marker: { color: "#1e3a5f" } },
    ],
    {
      template: "plotly_white",
      font: { family: "Inter, sans-serif", color: "#334155" },
      barmode: "group",
      margin: { l: 55, r: 20, t: 18, b: 80 },
      yaxis: { title: "Spearman Rank Correlation (ρ)", gridcolor: "#eef2f6" },
      xaxis: { title: "Weather Lead Time (Weeks Before Outcome)" },
      legend: { orientation: "h", y: -0.25, x: 0.5, xanchor: "center" },
    },
    PLOTLY_CFG
  );
}

document.getElementById("spearmanOutcome").addEventListener("change", renderSpearmanChart);

/* ---------- Tab 4: Datasets & Architecture ---------- */
async function loadDatasets() {
  if (!state.datasets) {
    const res = await fetch("/api/datasets");
    state.datasets = await res.json();
  }
  const d = state.datasets;
  document.getElementById("datasetInvTbody").innerHTML = d.inventory
    .map(
      (r) => `<tr>
        <td><strong>${r.dataset}</strong></td>
        <td>${r.train.toLocaleString()}</td>
        <td>${r.val.toLocaleString()}</td>
        <td>${r.test.toLocaleString()}</td>
        <td><strong>${r.total.toLocaleString()}</strong></td>
        <td><code>${r.classes.join(", ")}</code></td>
      </tr>`
    )
    .join("");

  document.getElementById("onionGallery").innerHTML = d.onion_samples
    .map((s) => `<div class="sample-thumb" title="${s.filename}"><img src="${s.url}" alt="${s.filename}" loading="lazy" /><span>${s.filename}</span></div>`)
    .join("");
  document.getElementById("tomatoGallery").innerHTML = d.tomato_samples
    .map((s) => `<div class="sample-thumb" title="${s.filename}"><img src="${s.url}" alt="${s.filename}" loading="lazy" /><span>${s.filename}</span></div>`)
    .join("");
}

/* Initial Boot */
loadSamples(true);
loadForecast();
