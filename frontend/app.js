const STORAGE_KEY = "dl_sentiment_session_v1";

const SMILEY_SVGS = {
  positive: `<svg viewBox="0 0 64 64" width="52" height="52"><circle cx="32" cy="32" r="30" fill="#68b674"/><circle cx="22" cy="24" r="3.6" fill="#fff"/><circle cx="42" cy="24" r="3.6" fill="#fff"/><path d="M20 38 Q32 49 44 38" fill="none" stroke="#fff" stroke-width="4" stroke-linecap="round"/></svg>`,
  neutral: `<svg viewBox="0 0 64 64" width="52" height="52"><circle cx="32" cy="32" r="30" fill="#f1c744"/><circle cx="22" cy="24" r="3.6" fill="#fff"/><circle cx="42" cy="24" r="3.6" fill="#fff"/><line x1="21" y1="41" x2="43" y2="41" stroke="#fff" stroke-width="4" stroke-linecap="round"/></svg>`,
  negative: `<svg viewBox="0 0 64 64" width="52" height="52"><circle cx="32" cy="32" r="30" fill="#df4b5f"/><circle cx="22" cy="24" r="3.6" fill="#fff"/><circle cx="42" cy="24" r="3.6" fill="#fff"/><path d="M20 44 Q32 34 44 44" fill="none" stroke="#fff" stroke-width="4" stroke-linecap="round"/></svg>`,
};

const DISPLAY_NAME = {
  positive: "Positive",
  neutral: "Average",
  negative: "Negative",
};

const RATING_CLASS = {
  positive: "rating-positive",
  neutral: "rating-average",
  negative: "rating-negative",
};

let viewMode = "live"; // "live" | "baseline"
let baselineData = null;
let sessionReviews = loadSessionReviews();

const els = {
  btnModeLive: document.getElementById("btnModeLive"),
  btnModeBaseline: document.getElementById("btnModeBaseline"),
  btnClearSession: document.getElementById("btnClearSession"),
  totalLabel: document.getElementById("totalLabel"),
  totalCount: document.getElementById("totalCount"),
  pctPositive: document.getElementById("pctPositive"),
  pctAverage: document.getElementById("pctAverage"),
  pctNegative: document.getElementById("pctNegative"),
  analyzeForm: document.getElementById("analyzeForm"),
  reviewInput: document.getElementById("reviewInput"),
  modelSelect: document.getElementById("modelSelect"),
  analyzeBtn: document.getElementById("analyzeBtn"),
  errorBanner: document.getElementById("errorBanner"),
  predictionResult: document.getElementById("predictionResult"),
  resultIcon: document.getElementById("resultIcon"),
  resultModelTag: document.getElementById("resultModelTag"),
  resultRating: document.getElementById("resultRating"),
  resultConfidence: document.getElementById("resultConfidence"),
  resultCleaned: document.getElementById("resultCleaned"),
  barPositive: document.getElementById("barPositive"),
  barAverage: document.getElementById("barAverage"),
  barNegative: document.getElementById("barNegative"),
  valPositive: document.getElementById("valPositive"),
  valAverage: document.getElementById("valAverage"),
  valNegative: document.getElementById("valNegative"),
  compareGrid: document.getElementById("compareGrid"),
  colHeadPositive: document.getElementById("colHeadPositive"),
  colHeadAverage: document.getElementById("colHeadAverage"),
  colHeadNegative: document.getElementById("colHeadNegative"),
  tbodyPositive: document.getElementById("tbodyPositive"),
  tbodyAverage: document.getElementById("tbodyAverage"),
  tbodyNegative: document.getElementById("tbodyNegative"),
  trendChart: document.getElementById("trendChart"),
  legendMeta: document.getElementById("legendMeta"),
  viewAllModal: document.getElementById("viewAllModal"),
  modalTitle: document.getElementById("modalTitle"),
  modalBody: document.getElementById("modalBody"),
  closeModalBtn: document.getElementById("closeModalBtn"),
};

function loadSessionReviews() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

function saveSessionReviews() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(sessionReviews));
  } catch {
    // Ignore storage quota errors.
  }
}

function getSessionStats() {
  const total = sessionReviews.length;
  const counts = { positive: 0, neutral: 0, negative: 0 };
  for (const item of sessionReviews) {
    if (counts[item.raw_sentiment] !== undefined) {
      counts[item.raw_sentiment] += 1;
    }
  }
  const percentages = {
    positive: total ? Number(((counts.positive / total) * 100).toFixed(2)) : 0,
    neutral: total ? Number(((counts.neutral / total) * 100).toFixed(2)) : 0,
    negative: total ? Number(((counts.negative / total) * 100).toFixed(2)) : 0,
  };
  return { total, counts, percentages };
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderSummaryBanner() {
  if (viewMode === "baseline" && baselineData) {
    els.totalLabel.innerHTML = "Dataset Total<br />Reviews";
    els.totalCount.textContent = baselineData.total_reviews.toLocaleString();
    els.pctPositive.textContent = `${baselineData.percentages.positive.toFixed(2)}%`;
    els.pctAverage.textContent = `${baselineData.percentages.neutral.toFixed(2)}%`;
    els.pctNegative.textContent = `${baselineData.percentages.negative.toFixed(2)}%`;
    return;
  }

  const stats = getSessionStats();
  els.totalLabel.innerHTML = "Total Analyzed<br />Reviews";
  els.totalCount.textContent = stats.total.toLocaleString();
  els.pctPositive.textContent = `${stats.percentages.positive.toFixed(2)}%`;
  els.pctAverage.textContent = `${stats.percentages.neutral.toFixed(2)}%`;
  els.pctNegative.textContent = `${stats.percentages.negative.toFixed(2)}%`;
}

function renderBreakdownTables() {
  const targets = [
    { key: "positive", tbody: els.tbodyPositive, head: els.colHeadPositive, label: "Positive" },
    { key: "neutral", tbody: els.tbodyAverage, head: els.colHeadAverage, label: "Average" },
    { key: "negative", tbody: els.tbodyNegative, head: els.colHeadNegative, label: "Negative" },
  ];

  for (const { key, tbody, head, label } of targets) {
    if (viewMode === "baseline" && baselineData) {
      head.textContent = "Category";
      const rows = baselineData.category_tables[key] || [];
      if (!rows.length) {
        tbody.innerHTML = `<tr class="empty-row"><td colspan="2">No category data</td></tr>`;
        continue;
      }
      tbody.innerHTML = rows
        .slice(0, 5)
        .map((r) => `<tr><td title="${escapeHtml(r.name)}">${escapeHtml(r.name)}</td><td>${r.score}%</td></tr>`)
        .join("");
    } else {
      head.textContent = "Analyzed Review";
      const items = sessionReviews.filter((r) => r.raw_sentiment === key).slice(0, 5);
      if (!items.length) {
        tbody.innerHTML = `<tr class="empty-row"><td colspan="2">No ${label.toLowerCase()} reviews analyzed yet</td></tr>`;
        continue;
      }
      tbody.innerHTML = items
        .map(
          (item) =>
            `<tr><td title="${escapeHtml(item.review)}">${escapeHtml(item.review)}</td><td>${item.confidence.toFixed(1)}%</td></tr>`
        )
        .join("");
    }
  }
}

function renderTrendChart() {
  const svg = els.trendChart;
  const width = 720;
  const height = 220;
  const pad = { top: 22, right: 34, bottom: 32, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const yTicks = [0, 20, 40, 60, 80, 100];
  const xCats = [
    { key: "positive", label: "Positive", x: pad.left + plotW * 0.08 },
    { key: "neutral", label: "Average", x: pad.left + plotW * 0.5 },
    { key: "negative", label: "Negative", x: pad.left + plotW * 0.92 },
  ];

  const yPos = (pct) => pad.top + plotH - (Math.max(0, Math.min(100, pct)) / 100) * plotH;

  let markup = "";

  // Gridlines + Y labels
  for (const tick of yTicks) {
    const y = yPos(tick);
    markup += `<line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="#e3e5ec" stroke-width="1" />`;
    markup += `<text x="${pad.left - 10}" y="${y + 4}" text-anchor="end" font-size="11" fill="#7c8295">${tick}</text>`;
  }

  // Vertical gridlines + X labels
  for (const cat of xCats) {
    markup += `<line x1="${cat.x}" y1="${pad.top}" x2="${cat.x}" y2="${pad.top + plotH}" stroke="#eceef3" stroke-width="1" />`;
    markup += `<text x="${cat.x}" y="${height - 10}" text-anchor="middle" font-size="12" fill="#5d6377" font-weight="600">${cat.label}</text>`;
  }

  // Y axis title
  markup += `<text x="15" y="${pad.top + plotH / 2}" text-anchor="middle" font-size="11" fill="#6f42c1" transform="rotate(-90 15 ${pad.top + plotH / 2})">Percentage</text>`;

  // Dataset Baseline line (green)
  if (baselineData) {
    const bPts = xCats.map((c) => ({ x: c.x, y: yPos(baselineData.percentages[c.key]), val: baselineData.percentages[c.key] }));
    const bPath = bPts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x},${p.y}`).join(" ");
    markup += `<path d="${bPath}" fill="none" stroke="#53a65e" stroke-width="2.5" />`;
    for (const p of bPts) {
      markup += `<circle cx="${p.x}" cy="${p.y}" r="4.5" fill="#ffffff" stroke="#53a65e" stroke-width="2.5"><title>Baseline: ${p.val}%</title></circle>`;
    }
  }

  // Live Session line (purple)
  const sessionStats = getSessionStats();
  if (sessionStats.total > 0) {
    const sPts = xCats.map((c) => ({ x: c.x, y: yPos(sessionStats.percentages[c.key]), val: sessionStats.percentages[c.key] }));
    const sPath = sPts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x},${p.y}`).join(" ");
    markup += `<path d="${sPath}" fill="none" stroke="#6f42c1" stroke-width="2.8" />`;
    for (const p of sPts) {
      markup += `<circle cx="${p.x}" cy="${p.y}" r="5" fill="#ffffff" stroke="#6f42c1" stroke-width="2.8"><title>Live Session: ${p.val}%</title></circle>`;
    }
    els.legendMeta.textContent = `${sessionStats.total} live review(s) vs ${(baselineData?.total_reviews || 0).toLocaleString()} dataset reviews`;
  } else {
    els.legendMeta.textContent = `Analyze a review to plot live session vs ${(baselineData?.total_reviews || 0).toLocaleString()} dataset reviews`;
  }

  svg.innerHTML = markup;
}

function renderDashboard() {
  els.btnModeLive.classList.toggle("active", viewMode === "live");
  els.btnModeBaseline.classList.toggle("active", viewMode === "baseline");
  renderSummaryBanner();
  renderBreakdownTables();
  renderTrendChart();
}

function showPrediction(data) {
  const primary = data.primary;
  const rawKey = primary.raw_sentiment;

  els.predictionResult.classList.remove("hidden");
  els.resultIcon.innerHTML = SMILEY_SVGS[rawKey] || SMILEY_SVGS.neutral;
  els.resultModelTag.textContent = primary.model;
  els.resultRating.textContent = primary.rating;
  els.resultRating.className = `result-rating ${RATING_CLASS[rawKey] || ""}`;
  els.resultConfidence.textContent = `${primary.confidence.toFixed(2)}% confidence`;
  els.resultCleaned.textContent = data.cleaned_review;

  const pPos = primary.probabilities.Positive ?? 0;
  const pAvg = primary.probabilities.Average ?? 0;
  const pNeg = primary.probabilities.Negative ?? 0;

  els.barPositive.style.width = `${pPos}%`;
  els.barAverage.style.width = `${pAvg}%`;
  els.barNegative.style.width = `${pNeg}%`;
  els.valPositive.textContent = `${pPos.toFixed(1)}%`;
  els.valAverage.textContent = `${pAvg.toFixed(1)}%`;
  els.valNegative.textContent = `${pNeg.toFixed(1)}%`;

  const keys = Object.keys(data.predictions);
  if (keys.length > 1) {
    els.compareGrid.classList.remove("hidden");
    els.compareGrid.innerHTML = keys
      .map((k) => {
        const pred = data.predictions[k];
        return `
          <div class="compare-item">
            <span class="compare-model">${pred.model}</span>
            <span class="compare-val ${RATING_CLASS[pred.raw_sentiment] || ""}">
              ${pred.rating} (${pred.confidence.toFixed(2)}%)
            </span>
          </div>
        `;
      })
      .join("");
  } else {
    els.compareGrid.classList.add("hidden");
    els.compareGrid.innerHTML = "";
  }
}

function openViewAllModal(sentimentKey) {
  const label = DISPLAY_NAME[sentimentKey] || sentimentKey;
  if (viewMode === "baseline" && baselineData) {
    const rows = baselineData.category_tables[sentimentKey] || [];
    els.modalTitle.textContent = `${label} Sentiment — Dataset Category Breakdown`;
    els.modalBody.innerHTML = rows
      .map(
        (r) => `
          <div class="modal-review-item">
            <span class="modal-review-text"><strong>${escapeHtml(r.name)}</strong> (${r.count.toLocaleString()} reviews)</span>
            <span class="modal-review-meta">${r.score}%</span>
          </div>
        `
      )
      .join("");
  } else {
    const items = sessionReviews.filter((r) => r.raw_sentiment === sentimentKey);
    els.modalTitle.textContent = `${label} Sentiment — Analyzed Reviews (${items.length})`;
    if (!items.length) {
      els.modalBody.innerHTML = `<p style="color:#6c7284;">No ${label.toLowerCase()} reviews analyzed in this session yet.</p>`;
    } else {
      els.modalBody.innerHTML = items
        .map(
          (item) => `
            <div class="modal-review-item">
              <span class="modal-review-text">${escapeHtml(item.review)}</span>
              <span class="modal-review-meta">${escapeHtml(item.model)} • ${item.confidence.toFixed(1)}%</span>
            </div>
          `
        )
        .join("");
    }
  }
  els.viewAllModal.classList.remove("hidden");
}

async function handleAnalyzeSubmit(event) {
  event.preventDefault();
  const review = els.reviewInput.value.trim();
  const model = els.modelSelect.value;

  els.errorBanner.classList.add("hidden");
  if (!review) {
    els.errorBanner.textContent = "Please enter a customer review first.";
    els.errorBanner.classList.remove("hidden");
    return;
  }

  els.analyzeBtn.disabled = true;
  els.analyzeBtn.textContent = "Processing...";
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ review, model }),
    });
    const payload = await res.json();
    if (!res.ok) {
      throw new Error(payload.error || "Prediction request failed.");
    }

    showPrediction(payload);

    // Record in live session and refresh dashboard
    sessionReviews.unshift({
      review: payload.raw_review,
      raw_sentiment: payload.primary.raw_sentiment,
      rating: payload.primary.rating,
      confidence: payload.primary.confidence,
      model: payload.primary.model,
      timestamp: new Date().toISOString(),
    });
    saveSessionReviews();
    viewMode = "live";
    renderDashboard();
  } catch (err) {
    els.errorBanner.textContent = err.message;
    els.errorBanner.classList.remove("hidden");
  } finally {
    els.analyzeBtn.disabled = false;
    els.analyzeBtn.textContent = "Analyze Review";
  }
}

async function init() {
  try {
    const res = await fetch("/api/baseline");
    if (res.ok) {
      baselineData = await res.json();
    }
  } catch {
    // Keep chart functional even if baseline fetch fails.
  }

  els.btnModeLive.addEventListener("click", () => {
    viewMode = "live";
    renderDashboard();
  });
  els.btnModeBaseline.addEventListener("click", () => {
    viewMode = "baseline";
    renderDashboard();
  });
  els.btnClearSession.addEventListener("click", () => {
    sessionReviews = [];
    saveSessionReviews();
    els.predictionResult.classList.add("hidden");
    renderDashboard();
  });

  document.querySelectorAll(".sample-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      els.reviewInput.value = chip.dataset.text || "";
      els.analyzeForm.requestSubmit();
    });
  });

  document.querySelectorAll(".view-all-btn").forEach((btn) => {
    btn.addEventListener("click", () => openViewAllModal(btn.dataset.sentiment));
  });

  els.closeModalBtn.addEventListener("click", () => els.viewAllModal.classList.add("hidden"));
  els.viewAllModal.addEventListener("click", (e) => {
    if (e.target === els.viewAllModal) {
      els.viewAllModal.classList.add("hidden");
    }
  });

  els.reviewInput.addEventListener("keydown", (e) => {
    if (e.ctrlKey && e.key === "Enter") {
      e.preventDefault();
      els.analyzeForm.requestSubmit();
    }
  });

  els.analyzeForm.addEventListener("submit", handleAnalyzeSubmit);
  renderDashboard();
}

init();
