"""Pulls a sample of historical Gmail messages and saves sender/timestamp/label
state to data/raw_messages.csv. One historical snapshot is sufficient — Gmail
preserves read/unread state from whenever the user last acted on the message."""

import argparse
import email.utils
import html
import re
from datetime import datetime, timezone

import pandas as pd
from googleapiclient.discovery import build

from gmail_auth import get_credentials

OUTPUT_PATH = "data/raw_messages.csv"


def parse_sender(from_header: str) -> str:
    _, address = email.utils.parseaddr(from_header or "")
    return address.lower()


def get_header(headers: list[dict], name: str) -> str:
    for header in headers:
        if header["name"].lower() == name.lower():
            return header["value"]
    return ""


UNSUB_URL = re.compile(r"<(https?://[^>]+)>")
METADATA_HEADERS = ["From", "Subject", "List-Unsubscribe"]


def parse_display_name(from_header: str) -> str:
    name, address = email.utils.parseaddr(from_header or "")
    return name or address


def unsubscribe_link(header_value: str) -> str:
    """First http(s) URL in a List-Unsubscribe header (mailto-only senders -> "")."""
    match = UNSUB_URL.search(header_value or "")
    return match.group(1) if match else ""


# Marketing mail pads its preview with invisible characters (zero-width
# joiners, combining grapheme joiners, soft hyphens) to hide body text from the
# inbox preview; strip them so they don't dominate the text embedding.
INVISIBLE = re.compile("[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180e\u200b-\u200f\u202a-\u202e"
                       "\u2060-\u206f\u3164\ufeff\uffa0]")


def clean_snippet(text: str) -> str:
    text = INVISIBLE.sub("", html.unescape(text or ""))
    return re.sub(r"\s+", " ", text).strip()


def to_row(msg: dict) -> dict:
    headers = msg.get("payload", {}).get("headers", [])
    label_ids = msg.get("labelIds", [])
    timestamp = datetime.fromtimestamp(int(msg["internalDate"]) / 1000, tz=timezone.utc)
    unsub_header = get_header(headers, "List-Unsubscribe")
    return {
        "message_id": msg["id"],
        "sender": parse_sender(get_header(headers, "From")),
        "sender_name": parse_display_name(get_header(headers, "From")),
        "subject": get_header(headers, "Subject"),
        "timestamp": timestamp.isoformat(),
        "is_unread": "UNREAD" in label_ids,
        "labels": ",".join(label_ids),
        "has_unsubscribe": bool(unsub_header),
        "unsubscribe_link": unsubscribe_link(unsub_header),
        # Gmail's ~200-char plain-text preview of the body; comes free with the
        # metadata response (no extra request, same read-only scope).
        "snippet": clean_snippet(msg.get("snippet", "")),
    }


def fetch_metadata(service, message_ids: list[str]) -> dict[str, dict]:
    """Fetches message metadata one request at a time, with the client's built-in
    retry/backoff. (Gmail batch requests were tried and dropped: Gmail limits
    concurrent requests per user, so a third or more of every batch came back
    rate-limited and the net speed was lower than this sequential loop.)"""
    results: dict[str, dict] = {}
    for msg_id in message_ids:
        results[msg_id] = (
            service.users().messages()
            .get(userId="me", id=msg_id, format="metadata", metadataHeaders=METADATA_HEADERS)
            .execute(num_retries=5)
        )
    return results


def gmail_service():
    return build("gmail", "v1", credentials=get_credentials())


def list_message_ids(service, target_count: int, query: str = "") -> list[str]:
    """Message IDs matching a Gmail search (cheap: 500 IDs per list call)."""
    message_ids: list[str] = []
    page_token = None
    while len(message_ids) < target_count:
        page = (
            service.users().messages()
            .list(userId="me", q=query, maxResults=min(500, target_count - len(message_ids)),
                  pageToken=page_token)
            .execute(num_retries=5)
        )
        message_ids.extend(m["id"] for m in page.get("messages", []))
        page_token = page.get("nextPageToken")
        if not page_token:
            break
    return message_ids


def pull_messages(target_count: int, query: str = "") -> pd.DataFrame:
    """`query` is a Gmail search string, e.g. "after:2026/09/01", to pull a
    date window instead of just the most recent `target_count` messages."""
    service = gmail_service()

    message_ids = list_message_ids(service, target_count, query)
    messages = fetch_metadata(service, message_ids)
    rows = [to_row(messages[msg_id]) for msg_id in message_ids if msg_id in messages]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--query", default="", help='Gmail search, e.g. "after:2026/09/01"')
    parser.add_argument("--output", default=OUTPUT_PATH)
    args = parser.parse_args()

    df = pull_messages(args.count, args.query)
    df.to_csv(args.output, index=False)
    print(f"Pulled {len(df)} messages across {df['sender'].nunique()} unique senders.")
    print(f"Saved to {args.output}")
