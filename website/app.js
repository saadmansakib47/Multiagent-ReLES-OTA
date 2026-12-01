const batchTabs = document.querySelector("#batchTabs");
const metricTabs = document.querySelector("#metricTabs");
const chartArea = document.querySelector("#chartArea");
const tableBody = document.querySelector("#resultsTable tbody");
const progressCount = document.querySelector("#progressCount");
const dataTimestamp = document.querySelector("#dataTimestamp");
const copyBibtexBtn = document.querySelector("#copyBibtexBtn");
const bibtexText = document.querySelector("#bibtexText");
const explainerTabs = document.querySelector("#explainerTabs");
const explainerDiagram = document.querySelector("#explainerDiagram");
const explainerCaption = document.querySelector("#explainerCaption");
const actionRunSelect = document.querySelector("#actionRunSelect");
const actionChart = document.querySelector("#actionChart");
const actionStatsBadge = document.querySelector("#actionStatsBadge");

let allRuns = [];
let actionDists = {};
let activeBatch = "all";
let activeMetric = "mean_return";
let explainerMode = "coordinated";

function renderExplainer() {
  const isCoord = explainerMode === "coordinated";
  explainerCaption.innerHTML = isCoord
    ? "Coordinated policies stagger heavy firmware transfers across the shared <code>25 Mbps</code> gateway while keeping memory overhead below the supervisory shield limit."
    : "Uncoordinated policies transmit simultaneously on the <code>25 Mbps</code> gateway, causing congestion latency spikes and triggering frequent supervisory safety shield overrides.";

  const ecus = [
    { name: "Engine-1", slot: isCoord ? 0 : 0, op: "MB" },
    { name: "Engine-2", slot: isCoord ? 1 : 0, op: "MB" },
    { name: "Braking-1", slot: isCoord ? 0 : 0, op: "MB" },
    { name: "Braking-2", slot: isCoord ? 2 : 0, op: "Mod" },
    { name: "Infotain-1", slot: isCoord ? 1 : 0, op: "Copy" },
    { name: "Infotain-2", slot: isCoord ? 2 : 0, op: "Copy" },
    { name: "Generic-1", slot: isCoord ? 3 : 0, op: "Mod" },
    { name: "Generic-2", slot: isCoord ? 3 : 0, op: "Copy" },
  ];

  const rows = ecus
    .map((e, idx) => {
      const y = 26 + idx * 24;
      const x = 165 + e.slot * 95;
      const w = isCoord ? 82 : 365;
      const fill = e.op === "MB" ? "#e5e5e5" : e.op === "Mod" ? "#7a7a7a" : "#0b0b0b";
      const txtFill = e.op === "MB" ? "#0b0b0b" : "#ffffff";
      return `
        <text x="12" y="${y + 13}" font-size="12" font-weight="700" fill="#0b0b0b">${e.name}</text>
        <rect x="160" y="${y}" width="385" height="18" fill="#ffffff" stroke="#cfcfcf" stroke-width="1"/>
        <rect x="${x}" y="${y + 2}" width="${w}" height="14" fill="${fill}" stroke="#0b0b0b" stroke-width="1"/>
        <text x="${x + 6}" y="${y + 13}" font-size="10" font-weight="800" fill="${txtFill}">${isCoord ? e.op : "CONTENTION / SHIELD"}</text>
      `;
    })
    .join("");

  const bwLabel = isCoord ? "Peak Load: ~18 / 25 Mbps (Safe)" : "Peak Load: >25 Mbps (Congested + Shielded)";
  explainerDiagram.innerHTML = `
    <svg viewBox="0 0 760 230" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="N=8 Gateway Scheduling Diagram">
      <text x="160" y="16" font-size="11" font-weight="800" fill="#606060">TIMELINE SLOTS (t=1..4) ON 25 MBPS SHARED GATEWAY</text>
      ${rows}
      <rect x="570" y="26" width="175" height="186" fill="#ffffff" stroke="#0b0b0b" stroke-width="2"/>
      <text x="584" y="52" font-size="12" font-weight="800" fill="#0b0b0b">GATEWAY &amp; SHIELD</text>
      <text x="584" y="80" font-size="11" font-weight="700" fill="#606060">Capacity: 25.0 Mbps</text>
      <text x="584" y="102" font-size="11" font-weight="700" fill="#0b0b0b">${bwLabel}</text>
      <line x1="584" y1="120" x2="731" y2="120" stroke="#cfcfcf" stroke-width="1.5"/>
      <text x="584" y="144" font-size="11" font-weight="700" fill="#606060">Supervisory Projection:</text>
      <text x="584" y="164" font-size="12" font-weight="800" fill="#0b0b0b">${isCoord ? "Low Override Rate" : "Frequent Fallback"}</text>
      <text x="584" y="192" font-size="11" font-weight="700" fill="#606060">Memory Budget ≤ 85%</text>
    </svg>
  `;
}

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
      const label = `${r.algorithm} · ${r.fleet_preset} (${r.type_cond ? "Type" : "Blind"}${r.agent_id ? "+ID" : ""})`;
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
  if (!runs.length) {
    tableBody.innerHTML = `<tr><td colspan="9">No runs in this batch yet.</td></tr>`;
    return;
  }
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

function renderActionDivergence(key) {
  const entry = actionDists[key];
  if (!entry || !entry.mean_proportions) {
    actionChart.innerHTML = `<div class="placeholder-note">No action distribution recorded for this configuration yet.</div>`;
    actionStatsBadge.textContent = "χ² / JSD";
    return;
  }
  const props = entry.mean_proportions;
  const types = ["engine", "braking", "infotainment", "generic"].filter((t) => props[t]);
  actionChart.innerHTML = types
    .map((t) => {
      const p = props[t];
      const c = (p.copy * 100).toFixed(1);
      const m = (p.modify * 100).toFixed(1);
      const mb = (p.mb * 100).toFixed(1);
      return `
        <div class="bar-row">
          <div class="bar-label">${t.toUpperCase()}</div>
          <div class="stack-track" title="Copy ${c}% | Modify ${m}% | MB ${mb}%">
            <div class="stack-seg-copy" style="width:${c}%"></div>
            <div class="stack-seg-mod" style="width:${m}%"></div>
            <div class="stack-seg-mb" style="width:${mb}%"></div>
          </div>
          <div class="bar-val">${c}% / ${m}% / ${mb}%</div>
        </div>
      `;
    })
    .join("");

  if (entry.chi2 != null) {
    actionStatsBadge.textContent = `χ²=${entry.chi2.toFixed(1)} | max JSD=${(entry.max_jsd || 0).toFixed(3)}`;
  } else {
    actionStatsBadge.textContent = "Run statistical_battery.py for χ²";
  }
}

function render() {
  const runs = filterRuns();
  renderChart(runs);
  renderTable(runs);
}

explainerTabs.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-mode]");
  if (!btn) return;
  explainerTabs.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  explainerMode = btn.dataset.mode;
  renderExplainer();
});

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

actionRunSelect.addEventListener("change", (e) => renderActionDivergence(e.target.value));

copyBibtexBtn.addEventListener("click", async () => {
  await navigator.clipboard.writeText(bibtexText.textContent);
  copyBibtexBtn.textContent = "Copied";
  setTimeout(() => { copyBibtexBtn.textContent = "Copy BibTeX"; }, 1500);
});

async function init() {
  renderExplainer();
  const resp = await fetch("data/summary.json");
  const data = await resp.json();
  allRuns = data.runs || [];
  actionDists = data.action_distributions || {};

  const doneCount = allRuns.filter((r) => r.status === "DONE").length;
  progressCount.textContent = `${doneCount} / ${data.total_planned || allRuns.length} Runs`;
  dataTimestamp.textContent = `Updated: ${data.updated_at}`;

  const distKeys = Object.keys(actionDists);
  actionRunSelect.innerHTML = distKeys.map((k) => `<option value="${k}">${k}</option>`).join("");
  if (distKeys.length) {
    renderActionDivergence(distKeys[0]);
  }
  render();
}

init();
