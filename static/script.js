const form = document.getElementById("loanForm");
const resultDiv = document.getElementById("result");
const chartCtx = document.getElementById("confidenceChart");
const featureImportanceDiv = document.getElementById("featureImportance");
const riskBar = document.getElementById("riskBar");
const riskLabel = document.getElementById("riskLabel");
const historyList = document.getElementById("historyList");
const datasetInsightDiv = document.getElementById("datasetInsight");
const profileChartCtx = document.getElementById("profileChart");

let confidenceChart;
let profileChart;
let storedImportance = [];
const predictionHistory = [];
let featureStats = null;
let datasetInsights = null;

async function bootstrapMetadata() {
  try {
    const response = await fetch("/metadata");
    if (!response.ok) throw new Error("Metadata unavailable");
    const data = await response.json();
    featureStats = data.feature_stats ?? null;
    datasetInsights = data.dataset_insights ?? null;
    renderDatasetInsight();
  } catch (error) {
    console.warn("Unable to load metadata:", error.message);
  }
}

bootstrapMetadata();

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const formData = new FormData(form);
  const payload = Object.fromEntries(formData.entries());

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      throw new Error("Failed to get prediction");
    }

    const data = await response.json();
    showResult(data, payload);
    if (data.feature_importance) {
      storedImportance = data.feature_importance;
      plotFeatureImportance();
    }
  } catch (error) {
    resultDiv.innerHTML = `<div class="alert alert-danger">${error.message}</div>`;
  }
});

function showResult(data, payload) {
  const badgeClass =
    data.prediction === "Default" ? "bg-danger text-white" : "bg-success text-white";

  resultDiv.innerHTML = `
    <h2 class="mb-2">${data.prediction}</h2>
    <span class="prediction-pill ${badgeClass}">${data.confidence}% confidence</span>
    <p class="mt-3 mb-0">${data.message ?? "Prediction generated using the trained Random Forest model."}</p>
  `;

  drawConfidenceChart(data.confidence, data.prediction === "Default");
  updateRiskMeter(data);
  updateHistory(data, payload);
  drawProfileChart(payload);
}

function updateRiskMeter({ confidence, prediction }) {
  if (!riskBar || !riskLabel) return;
  const riskScore = prediction === "Default" ? confidence : 100 - confidence;
  riskBar.style.width = `${riskScore}%`;

  if (riskScore > 70) {
    riskBar.className = "progress-bar bg-danger";
  } else if (riskScore > 40) {
    riskBar.className = "progress-bar bg-warning";
  } else {
    riskBar.className = "progress-bar bg-success";
  }

  riskLabel.textContent = `${riskScore.toFixed(1)}% risk`;
}

function updateHistory(result, payload) {
  if (!historyList) return;
  const entry = {
    timestamp: new Date(),
    prediction: result.prediction,
    confidence: result.confidence,
    income: payload.Income,
    loan: payload.LoanAmount,
  };
  predictionHistory.unshift(entry);
  if (predictionHistory.length > 5) {
    predictionHistory.pop();
  }

  historyList.innerHTML = "";
  predictionHistory.forEach((item) => {
    const badgeClass =
      item.prediction === "Default"
        ? "badge rounded-pill text-bg-danger"
        : "badge rounded-pill text-bg-success";
    const li = document.createElement("li");
    li.className = "list-group-item d-flex justify-content-between align-items-start";
    li.innerHTML = `
      <div>
        <div class="fw-semibold">${item.prediction}</div>
        <small class="text-muted">Income ${Number(item.income).toLocaleString()} · Loan ${Number(
      item.loan
    ).toLocaleString()}</small>
      </div>
      <span class="${badgeClass}">${item.confidence}%</span>
    `;
    historyList.appendChild(li);
  });
}

function drawConfidenceChart(confidence, isDefault) {
  const color = isDefault ? "#dc3545" : "#28a745";
  if (confidenceChart) {
    confidenceChart.destroy();
  }

  confidenceChart = new Chart(chartCtx, {
    type: "doughnut",
    data: {
      labels: ["Confidence", "Uncertainty"],
      datasets: [
        {
          data: [confidence, 100 - confidence],
          backgroundColor: [color, "#dcdcdc"],
          hoverOffset: 4,
        },
      ],
    },
    options: {
      plugins: {
        legend: { position: "bottom" },
      },
    },
  });
}

function plotFeatureImportance() {
  if (!storedImportance.length) return;
  const sorted = storedImportance.sort((a, b) => b.value - a.value).slice(0, 8);
  Plotly.newPlot(
    featureImportanceDiv,
    [
      {
        x: sorted.map((item) => item.value),
        y: sorted.map((item) => item.feature),
        type: "bar",
        orientation: "h",
        marker: { color: "#667eea" },
      },
    ],
    {
      margin: { l: 140, r: 20, t: 10, b: 40 },
      xaxis: { title: "Importance" },
    },
    { responsive: true }
  );
}

function drawProfileChart(payload) {
  if (!featureStats || !profileChartCtx) return;
  const labels = Object.keys(payload);
  const applicantValues = labels.map((key) => Number(payload[key]));
  const datasetValues = labels.map((key) => featureStats[key]?.mean ?? 0);
  const mins = labels.map((key) => featureStats[key]?.min ?? 0);
  const ranges = labels.map((key) => {
    const stats = featureStats[key];
    const spread = stats ? stats.max - stats.min : 0;
    return spread === 0 ? 1 : spread;
  });

  const normalize = (value, idx) => (value - mins[idx]) / ranges[idx];
  const normalizedApplicant = applicantValues.map(normalize);
  const normalizedDataset = datasetValues.map(normalize);

  if (profileChart) profileChart.destroy();
  profileChart = new Chart(profileChartCtx, {
    type: "radar",
    data: {
      labels,
      datasets: [
        {
          label: "Applicant",
          data: normalizedApplicant,
          borderColor: "#ff6384",
          backgroundColor: "rgba(255, 99, 132, 0.2)",
          borderWidth: 2,
        },
        {
          label: "Dataset Mean",
          data: normalizedDataset,
          borderColor: "#36a2eb",
          backgroundColor: "rgba(54, 162, 235, 0.2)",
          borderWidth: 2,
        },
      ],
    },
    options: {
      responsive: true,
      scales: {
        r: {
          min: 0,
          max: 1,
          ticks: { stepSize: 0.2 },
          grid: { color: "rgba(0,0,0,0.1)" },
        },
      },
      plugins: {
        legend: { position: "bottom" },
      },
    },
  });
}

function renderDatasetInsight() {
  if (!datasetInsightDiv || !datasetInsights || !datasetInsights.credit_default_rate) {
    return;
  }
  const { bins, rates } = datasetInsights.credit_default_rate;
  Plotly.newPlot(
    datasetInsightDiv,
    [
      {
        x: bins,
        y: rates.map((value) => Math.round(value * 10000) / 100),
        type: "scatter",
        mode: "lines+markers",
        line: { color: "#8e44ad", width: 3 },
        fill: "tozeroy",
        hovertemplate: "%{x}<br>%{y}% default rate<extra></extra>",
      },
    ],
    {
      margin: { t: 20, r: 20, l: 50, b: 40 },
      yaxis: { title: "Default Rate (%)", rangemode: "tozero" },
      xaxis: { title: "Credit Score Bucket" },
    },
    { responsive: true }
  );
}

