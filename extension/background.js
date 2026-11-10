// Polls the local dashboard's cached predictions (not a live Gmail pull --
// that stays a manual popup action, to avoid burning the Gmail API's
// per-minute quota on a timer) and reflects the flagged count on the badge.

const API_BASE = "http://127.0.0.1:5050";
const ALARM_NAME = "poll-predictions";
const POLL_MINUTES = 15;

chrome.runtime.onInstalled.addListener(() => {
  chrome.alarms.create(ALARM_NAME, { periodInMinutes: POLL_MINUTES });
  pollAndUpdateBadge();
});

chrome.runtime.onStartup.addListener(pollAndUpdateBadge);

chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === ALARM_NAME) pollAndUpdateBadge();
});

async function pollAndUpdateBadge() {
  try {
    const res = await fetch(`${API_BASE}/api/predictions`);
    if (!res.ok) throw new Error(`status ${res.status}`);
    const data = await res.json();

    await chrome.storage.local.set({ lastPredictions: data, lastPollError: null });

    if (!data.has_data || data.n_flagged === 0) {
      chrome.action.setBadgeText({ text: "" });
      return;
    }
    chrome.action.setBadgeText({ text: String(data.n_flagged) });
    chrome.action.setBadgeBackgroundColor({ color: "#a12a2a" });
  } catch (err) {
    // Dashboard server likely isn't running locally -- fail quietly, note it
    // for the popup, leave the badge as it was.
    await chrome.storage.local.set({ lastPollError: String(err) });
  }
}
