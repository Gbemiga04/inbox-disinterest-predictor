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
const presetEl = document.getElementById("threshold-preset");
const customRowEl = document.getElementById("custom-row");
const sliderEl = document.getElementById("threshold-slider");
const sliderValueEl = document.getElementById("threshold-value");
const tradeoffEl = document.getElementById("tradeoff");
const unsubOnlyEl = document.getElementById("unsub-only");
const sortByEl = document.getElementById("sort-by");
const scopeButtons = [...document.querySelectorAll(".seg-btn")];

let latestData = null;
const filterState = {
  query: "",
  scope: "flagged", // "flagged" | "all"
  unsubOnly: false,
  sortBy: "confidence", // "confidence" | "messages" | "recency"
};

// Flagging threshold: flag a sender when P(uninterested) > threshold. Presets
// come from the dashboard (/api/predictions -> presets), computed from the
// model's out-of-fold operating curve; the choice is saved in storage and the
// background worker uses it for the badge count too.
const thresholdState = { preset: "protect90", custom: 0.5 };

function presetsFrom(data) {
  return (data && data.presets) || [];
}

function currentThreshold(data) {
  if (thresholdState.preset === "custom") return thresholdState.custom;
  const p = presetsFrom(data).find((x) => x.id === thresholdState.preset);
  if (p) return p.threshold;
  return data && typeof data.threshold === "number" ? data.threshold : 0.5;
}

// Re-label locally so changing the threshold doesn't need a server round trip.
function relabel(data) {
  const t = currentThreshold(data);
  const minMessages = data.min_messages || 2;
  return data.rows.map((r) => ({
    ...r,
    model_label:
      r.message_count < minMessages ? "insufficient" : r.model_proba > t ? "uninterested" : "interested",
  }));
}

function nearestPoint(curve, t) {
  if (!curve || !curve.length) return null;
  return curve.reduce((best, p) => (Math.abs(p.threshold - t) < Math.abs(best.threshold - t) ? p : best));
}

function renderThresholdControl(data) {
  const presets = presetsFrom(data);
  // Rebuild options from the server's presets (their thresholds change as labels grow).
  if (presets.length) {
    presetEl.innerHTML = "";
    for (const p of presets) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = `${p.name} (${p.threshold.toFixed(2)})`;
      presetEl.appendChild(opt);
    }
    const custom = document.createElement("option");
    custom.value = "custom";
    custom.textContent = "Custom";
    presetEl.appendChild(custom);
    if (thresholdState.preset !== "custom" && !presets.some((p) => p.id === thresholdState.preset)) {
      thresholdState.preset = presets[0].id;
    }
  }
  presetEl.value = thresholdState.preset;

  const t = currentThreshold(data);
  customRowEl.hidden = thresholdState.preset !== "custom";
  sliderEl.value = t.toFixed(2);
  sliderValueEl.textContent = t.toFixed(2);

  const pt = nearestPoint(data && data.curve, t);
  const rule = data && data.rule_point;
  tradeoffEl.innerHTML = "";
  if (pt) {
    const pct = (x) => `${Math.round(x * 100)}%`;
    const b = (text) => {
      const el = document.createElement("b");
      el.textContent = text;
      return el;
    };
    tradeoffEl.append(
      "On your labeled senders this keeps ", b(pct(pt.recall_interested)),
      " of interested senders and flags ", b(pct(pt.share_uninterested_flagged)),
      " of uninterested ones",
      rule ? ` (never-opened rule: ${pct(rule.recall_interested)} / ${pct(rule.share_uninterested_flagged)}).` : "."
    );
    tradeoffEl.title =
      "Measured on held-out (out-of-fold) predictions; presets are picked on the same data, so slightly optimistic.";
  }
}

async function saveThreshold() {
  await chrome.storage.local.set({ thresholdChoice: { ...thresholdState } });
  // Let the background worker update the badge count for the new threshold.
  chrome.runtime.sendMessage({ type: "threshold-changed" }).catch(() => {});
}

function thresholdQuery() {
  return thresholdState.preset === "custom"
    ? `threshold=${thresholdState.custom.toFixed(2)}`
    : `preset=${encodeURIComponent(thresholdState.preset)}`;
}

function setStatus(text, isError) {
  statusEl.textContent = text;
  statusEl.className = isError ? "status error" : "status";
}

function applyFilters(rows) {
  let out = rows;

  if (filterState.scope === "flagged") {
    out = out.filter((r) => r.model_label === "uninterested");
  }
  if (filterState.unsubOnly) {
    out = out.filter((r) => r.has_unsubscribe);
  }
  if (filterState.query) {
    const q = filterState.query.toLowerCase();
    out = out.filter(
      (r) => r.sender.toLowerCase().includes(q) || (r.sender_name || "").toLowerCase().includes(q)
    );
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

// Only follow real web links from the List-Unsubscribe header.
function safeHttpUrl(url) {
  try {
    const u = new URL(url);
    return u.protocol === "https:" || u.protocol === "http:" ? u.href : null;
  } catch {
    return null;
  }
}

function makeLink(className, text, href, title) {
  const a = document.createElement("a");
  a.className = className;
  a.textContent = text;
  a.href = href;
  a.target = "_blank";
  a.rel = "noopener noreferrer";
  if (title) a.title = title;
  return a;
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
  sender.textContent = row.sender_name || row.sender;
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

  const unsubUrl = row.unsubscribe_link ? safeHttpUrl(row.unsubscribe_link) : null;
  if (unsubUrl) {
    bottom.appendChild(
      makeLink("unsub", "Unsubscribe ↗", unsubUrl,
        "Opens the sender's own unsubscribe page -- nothing happens until you confirm there")
    );
  } else if (row.has_unsubscribe) {
    const unsub = document.createElement("span");
    unsub.className = "unsub muted";
    unsub.textContent = "email unsubscribe";
    unsub.title = "This sender only offers unsubscribe by email";
    bottom.appendChild(unsub);
  }

  const meta = document.createElement("div");
  meta.className = "row-meta";
  const metaText = document.createElement("span");
  metaText.textContent = `${row.sender_name ? row.sender + " · " : ""}${row.message_count} msg${row.message_count === 1 ? "" : "s"} · last seen ${Math.round(row.recency_days)}d ago`;
  meta.appendChild(metaText);
  const gmailUrl = row.gmail_link ? safeHttpUrl(row.gmail_link) : null;
  if (gmailUrl) {
    meta.appendChild(document.createTextNode(" · "));
    meta.appendChild(makeLink("gmail-link", "Open in Gmail", gmailUrl, "Show this sender's emails in Gmail"));
  }

  li.appendChild(top);
  li.appendChild(bottom);
  li.appendChild(meta);
  return li;
}

function renderList() {
  if (!latestData || !latestData.has_data) return;

  renderThresholdControl(latestData);
  const rows = relabel(latestData);
  const filtered = applyFilters(rows);
  listEl.innerHTML = "";

  if (filtered.length === 0) {
    emptyEl.hidden = false;
  } else {
    emptyEl.hidden = true;
    for (const row of filtered) listEl.appendChild(renderRow(row));
  }

  footerEl.textContent = `Showing ${filtered.length} of ${latestData.n} senders`;

  const nFlagged = rows.filter((r) => r.model_label === "uninterested").length;
  const when = latestData.refreshed_at ? new Date(latestData.refreshed_at).toLocaleString() : "unknown";
  setStatus(`${nFlagged} flagged of ${latestData.n} senders · updated ${when}`, false);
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

  renderList();
}

async function loadFromCacheThenNetwork() {
  const { lastPredictions, thresholdChoice } = await chrome.storage.local.get([
    "lastPredictions",
    "thresholdChoice",
  ]);
  if (thresholdChoice) Object.assign(thresholdState, thresholdChoice);
  if (lastPredictions) render(lastPredictions);

  try {
    const res = await fetch(`${API_BASE}/api/predictions?${thresholdQuery()}`);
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

presetEl.addEventListener("change", () => {
  if (presetEl.value === "custom") {
    // Start the slider from whatever threshold was in effect.
    thresholdState.custom = currentThreshold(latestData);
  }
  thresholdState.preset = presetEl.value;
  saveThreshold();
  renderList();
});

sliderEl.addEventListener("input", () => {
  thresholdState.preset = "custom";
  thresholdState.custom = parseFloat(sliderEl.value);
  sliderValueEl.textContent = thresholdState.custom.toFixed(2);
  renderList();
});

sliderEl.addEventListener("change", saveThreshold);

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
