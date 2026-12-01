const batchTabs = document.querySelector("#batchTabs");
const metricTabs = document.querySelector("#metricTabs");
const chartArea = document.querySelector("#chartArea");
const tableBody = document.querySelector("#resultsTable tbody");
const progressCount = document.querySelector("#progressCount");
const dataTimestamp = document.querySelector("#dataTimestamp");
const copyBibtexBtn = document.querySelector("#copyBibtexBtn");
const bibtexText = document.querySelector("#bibtexText");

let allRuns = [];
let activeBatch = "all";
let activeMetric = "mean_return";

function filterRuns() {
  if (activeBatch === "all") {
    return allRuns.filter((r) => r.status === "DONE");
  }
  return allRuns.filter((r) => r.batch === activeBatch);
}

function formatMetricValue(run, metric) {
  if (run.status !== "DONE") return "Pending";
  if (metric === "mean_return") return `${run.mean_return.toFixed(2)} ± ${run.ci_95.toFixed(2)}`;
  if (metric === "mean_payload_cost") return `${Math.round(run.mean_payload_cost).toLocaleString()} B`;
  return `${(run.shield_rate * 100).toFixed(2)}%`;
}

function renderChart(runs) {
  const done = runs.filter((r) => r.status === "DONE");
  if (!done.length) {
    chartArea.innerHTML = `<div class="placeholder-note">Runs for this batch are queued in Stage B and will appear here once completed.</div>`;
    return;
  }

  const values = done.map((r) =>
    activeMetric === "shield_rate_pct" ? r.shield_rate * 100 : Math.abs(r[activeMetric])
  );
  const maxVal = Math.max(...values, 1e-6);

  chartArea.innerHTML = done
    .map((r, i) => {
      const pct = Math.max(4, Math.round((values[i] / maxVal) * 100));
      const label = `${r.algorithm} (${r.type_cond ? "Type" : "Blind"}${r.agent_id ? "+ID" : ""})`;
      return `
        <div class="bar-row">
          <div class="bar-label" title="${label}">${label}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
          <div class="bar-val">${formatMetricValue(r, activeMetric)}</div>
        </div>
      `;
    })
    .join("");
}

function renderTable(runs) {
  tableBody.innerHTML = runs
    .map((r) => {
      const ret = r.status === "DONE" ? `${r.mean_return.toFixed(2)} ± ${r.ci_95.toFixed(2)}` : "—";
      const pay = r.status === "DONE" ? Math.round(r.mean_payload_cost).toLocaleString() : "—";
      const sh = r.status === "DONE" ? `${(r.shield_rate * 100).toFixed(2)}%` : "—";
      return `
        <tr>
          <td>#${r.run_index}</td>
          <td><strong>${r.algorithm}</strong></td>
          <td>${r.fleet_preset}</td>
          <td>${r.type_cond ? "On" : "Off"}</td>
          <td>${r.agent_id ? "On" : "Off"}</td>
          <td>${ret}</td>
          <td>${pay}</td>
          <td>${sh}</td>
          <td>${r.status}</td>
        </tr>
      `;
    })
    .join("");
}

function render() {
  const runs = filterRuns();
  renderChart(runs);
  renderTable(runs);
}

batchTabs.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-batch]");
  if (!btn) return;
  batchTabs.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  activeBatch = btn.dataset.batch;
  render();
});

metricTabs.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-metric]");
  if (!btn) return;
  metricTabs.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  activeMetric = btn.dataset.metric;
  render();
});

copyBibtexBtn.addEventListener("click", async () => {
  await navigator.clipboard.writeText(bibtexText.textContent);
  copyBibtexBtn.textContent = "Copied";
  setTimeout(() => { copyBibtexBtn.textContent = "Copy BibTeX"; }, 1500);
});

async function init() {
  const resp = await fetch("data/summary.json");
  const data = await resp.json();
  allRuns = data.runs || [];
  const doneCount = allRuns.filter((r) => r.status === "DONE").length;
  progressCount.textContent = `${doneCount} / ${data.total_planned || allRuns.length} Runs`;
  dataTimestamp.textContent = `Updated: ${data.updated_at}`;
  render();
}

init();
