// Injects a floating action button into Gmail (bottom-right, always visible)
// that toggles a panel showing the same predictions UI as the toolbar popup.
// Runs inside a Shadow DOM so Gmail's styles can't leak in and this button's
// styles can't leak onto Gmail.

(function () {
  if (window.__inboxDisinterestFabInjected) return;
  window.__inboxDisinterestFabInjected = true;

  const host = document.createElement("div");
  host.id = "inbox-disinterest-fab-host";
  Object.assign(host.style, {
    position: "fixed",
    bottom: "20px",
    right: "20px",
    zIndex: "2147483647",
  });
  document.documentElement.appendChild(host);

  const shadow = host.attachShadow({ mode: "open" });

  const style = document.createElement("style");
  style.textContent = `
    :host { all: initial; }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }

    .fab {
      width: 52px;
      height: 52px;
      border-radius: 50%;
      background: linear-gradient(135deg, #2a78d6, #1c5cab);
      border: none;
      cursor: pointer;
      box-shadow: 0 4px 14px rgba(11, 11, 11, 0.28);
      display: flex;
      align-items: center;
      justify-content: center;
      position: relative;
      transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .fab:hover {
      transform: translateY(-2px);
      box-shadow: 0 6px 20px rgba(11, 11, 11, 0.32);
    }
    .fab svg { width: 24px; height: 24px; }

    .badge {
      position: absolute;
      top: -3px;
      right: -3px;
      background: #d03b3b;
      color: #ffffff;
      font-size: 11px;
      font-weight: 700;
      border-radius: 999px;
      min-width: 19px;
      height: 19px;
      padding: 0 4px;
      display: none;
      align-items: center;
      justify-content: center;
      border: 2px solid #fcfcfb;
    }

    .panel-wrap {
      position: fixed;
      bottom: 84px;
      right: 20px;
      width: 380px;
      height: 560px;
      max-height: calc(100vh - 120px);
      box-shadow: 0 16px 40px rgba(11, 11, 11, 0.30);
      border-radius: 12px;
      overflow: hidden;
      display: none;
      border: 1px solid rgba(11, 11, 11, 0.10);
      background: #fcfcfb;
    }
    .panel-wrap.open { display: block; }
    iframe { width: 100%; height: 100%; border: none; display: block; }
  `;
  shadow.appendChild(style);

  const panelWrap = document.createElement("div");
  panelWrap.className = "panel-wrap";
  const iframe = document.createElement("iframe");
  iframe.src = chrome.runtime.getURL("popup.html?embedded=1");
  iframe.title = "Inbox Disinterest Predictor";
  panelWrap.appendChild(iframe);

  const fab = document.createElement("button");
  fab.className = "fab";
  fab.title = "Inbox Disinterest Predictor";
  fab.innerHTML = `
    <svg viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <rect x="3" y="5" width="18" height="14" rx="2"></rect>
      <path d="M3 7l9 6 9-6"></path>
    </svg>
    <span class="badge"></span>
  `;
  const badge = fab.querySelector(".badge");

  fab.addEventListener("click", () => {
    panelWrap.classList.toggle("open");
  });

  shadow.appendChild(panelWrap);
  shadow.appendChild(fab);

  function updateBadge() {
    chrome.storage.local.get("lastPredictions", ({ lastPredictions }) => {
      const n = lastPredictions?.n_flagged ?? 0;
      badge.textContent = n > 99 ? "99+" : String(n);
      badge.style.display = n > 0 ? "flex" : "none";
    });
  }

  updateBadge();
  chrome.storage.onChanged.addListener((changes, area) => {
    if (area === "local" && changes.lastPredictions) updateBadge();
  });
})();
