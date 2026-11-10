const API_BASE = "http://127.0.0.1:5050";

if (new URLSearchParams(location.search).get("embedded") === "1") {
  document.body.classList.add("embedded");
}

const statusEl = document.getElementById("status");
const listEl = document.getElementById("list");
const emptyEl = document.getElementById("empty");
const footerEl = document.getElementById("footer");
const refreshBtn = document.getElementById("refresh-btn");
const searchEl = document.getElementById("search");
const minConfidenceEl = document.getElementById("min-confidence");
const unsubOnlyEl = document.getElementById("unsub-only");
const sortByEl = document.getElementById("sort-by");
const scopeButtons = [...document.querySelectorAll(".seg-btn")];

let latestData = null;
const filterState = {
  query: "",
  scope: "flagged", // "flagged" | "all"
  minConfidence: 0.75,
  unsubOnly: false,
  sortBy: "confidence", // "confidence" | "messages" | "recency"
};

function setStatus(text, isError) {
  statusEl.textContent = text;
  statusEl.className = isError ? "status error" : "status";
}

function applyFilters(rows) {
  let out = rows;

  if (filterState.scope === "flagged") {
    out = out.filter((r) => r.model_label === "uninterested");
  }
  if (filterState.minConfidence > 0) {
    out = out.filter(
      (r) => r.model_label !== "insufficient" && r.model_proba >= filterState.minConfidence
    );
  }
  if (filterState.unsubOnly) {
    out = out.filter((r) => r.has_unsubscribe);
  }
  if (filterState.query) {
    const q = filterState.query.toLowerCase();
    out = out.filter((r) => r.sender.toLowerCase().includes(q));
  }

  const unscored = (r) => (r.model_label === "insufficient" ? 1 : 0);
  const sorters = {
    confidence: (a, b) => unscored(a) - unscored(b) || b.model_proba - a.model_proba,
    messages: (a, b) => b.message_count - a.message_count,
    recency: (a, b) => a.recency_days - b.recency_days,
  };
  out = [...out].sort(sorters[filterState.sortBy]);

  return out;
}

function renderRow(row) {
  const li = document.createElement("li");
  const STATUS = {
    uninterested: { cls: "critical", text: "⚑ Likely uninterested" },
    interested: { cls: "good", text: "✓ Likely interested" },
    insufficient: { cls: "neutral", text: "? Not enough data" },
  };
  const { cls: statusClass, text: statusText } = STATUS[row.model_label] || STATUS.insufficient;
  const isUnscored = statusClass === "neutral";
  const pct = isUnscored ? 0 : Math.round(row.model_proba * 100);

  const top = document.createElement("div");
  top.className = "row-top";

  const sender = document.createElement("span");
  sender.className = "sender";
  sender.textContent = row.sender;
  sender.title = row.sender;

  const badge = document.createElement("span");
  badge.className = `badge ${statusClass}`;
  badge.textContent = statusText;

  top.appendChild(sender);
  top.appendChild(badge);

  const bottom = document.createElement("div");
  bottom.className = "row-bottom";

  const meter = document.createElement("div");
  meter.className = "meter";
  const fill = document.createElement("div");
  fill.className = `meter-fill ${statusClass}`;
  fill.style.width = `${pct}%`;
  meter.appendChild(fill);

  const label = document.createElement("span");
  label.className = "meter-label";
  label.textContent = isUnscored ? "—" : `${pct}%`;

  bottom.appendChild(meter);
  bottom.appendChild(label);

  if (row.has_unsubscribe) {
    const unsub = document.createElement("span");
    unsub.className = "unsub";
    unsub.textContent = "unsubscribe";
    bottom.appendChild(unsub);
  }

  const meta = document.createElement("div");
  meta.className = "row-meta";
  meta.textContent = `${row.message_count} msg${row.message_count === 1 ? "" : "s"} · last seen ${Math.round(row.recency_days)}d ago`;

  li.appendChild(top);
  li.appendChild(bottom);
  li.appendChild(meta);
  return li;
}

function renderList() {
  if (!latestData || !latestData.has_data) return;

  const filtered = applyFilters(latestData.rows);
  listEl.innerHTML = "";

  if (filtered.length === 0) {
    emptyEl.hidden = false;
  } else {
    emptyEl.hidden = true;
    for (const row of filtered) listEl.appendChild(renderRow(row));
  }

  footerEl.textContent = `Showing ${filtered.length} of ${latestData.n} senders`;
}

function render(data) {
  latestData = data;

  if (!data.has_data) {
    setStatus('No predictions yet -- click "Refresh".', false);
    listEl.innerHTML = "";
    emptyEl.hidden = true;
    footerEl.textContent = "";
    return;
  }

  const when = data.refreshed_at ? new Date(data.refreshed_at).toLocaleString() : "unknown";
  setStatus(`${data.n_flagged} flagged of ${data.n} senders · updated ${when}`, false);
  renderList();
}

async function loadFromCacheThenNetwork() {
  const { lastPredictions } = await chrome.storage.local.get("lastPredictions");
  if (lastPredictions) render(lastPredictions);

  try {
    const res = await fetch(`${API_BASE}/api/predictions`);
    if (!res.ok) throw new Error(`status ${res.status}`);
    const data = await res.json();
    chrome.storage.local.set({ lastPredictions: data });
    render(data);
  } catch (err) {
    if (!lastPredictions) {
      setStatus("Can't reach the dashboard server. Is it running? (python src/dashboard.py)", true);
    }
  }
}

refreshBtn.addEventListener("click", async () => {
  refreshBtn.disabled = true;
  setStatus("Refreshing from Gmail…", false);
  try {
    const res = await fetch(`${API_BASE}/api/refresh`, { method: "POST" });
    const data = await res.json();
    if (data.status !== "ok") {
      setStatus(data.message || "Refresh failed.", true);
    } else {
      await loadFromCacheThenNetwork();
    }
  } catch (err) {
    setStatus("Can't reach the dashboard server. Is it running? (python src/dashboard.py)", true);
  } finally {
    refreshBtn.disabled = false;
  }
});

searchEl.addEventListener("input", () => {
  filterState.query = searchEl.value.trim();
  renderList();
});

minConfidenceEl.addEventListener("change", () => {
  filterState.minConfidence = parseFloat(minConfidenceEl.value);
  renderList();
});

unsubOnlyEl.addEventListener("change", () => {
  filterState.unsubOnly = unsubOnlyEl.checked;
  renderList();
});

sortByEl.addEventListener("change", () => {
  filterState.sortBy = sortByEl.value;
  renderList();
});

scopeButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    scopeButtons.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    filterState.scope = btn.dataset.scope;
    renderList();
  });
});

loadFromCacheThenNetwork();
