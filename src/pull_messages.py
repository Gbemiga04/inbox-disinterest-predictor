"""Pulls a sample of historical Gmail messages and saves sender/timestamp/label
state to data/raw_messages.csv. One historical snapshot is sufficient — Gmail
preserves read/unread state from whenever the user last acted on the message."""

import argparse
import email.utils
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


def pull_messages(target_count: int) -> pd.DataFrame:
    creds = get_credentials()
    service = build("gmail", "v1", credentials=creds)

    message_ids: list[str] = []
    page_token = None
    while len(message_ids) < target_count:
        page = (
            service.users()
            .messages()
            .list(
                userId="me",
                maxResults=min(500, target_count - len(message_ids)),
                pageToken=page_token,
            )
            .execute()
        )
        message_ids.extend(m["id"] for m in page.get("messages", []))
        page_token = page.get("nextPageToken")
        if not page_token:
            break

    rows = []
    for msg_id in message_ids:
        msg = (
            service.users()
            .messages()
            .get(
                userId="me",
                id=msg_id,
                format="metadata",
                metadataHeaders=["From", "Subject"],
            )
            .execute()
        )
        headers = msg.get("payload", {}).get("headers", [])
        label_ids = msg.get("labelIds", [])
        timestamp = datetime.fromtimestamp(
            int(msg["internalDate"]) / 1000, tz=timezone.utc
        )
        rows.append(
            {
                "message_id": msg_id,
                "sender": parse_sender(get_header(headers, "From")),
                "subject": get_header(headers, "Subject"),
                "timestamp": timestamp.isoformat(),
                "is_unread": "UNREAD" in label_ids,
                "labels": ",".join(label_ids),
            }
        )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=300)
    args = parser.parse_args()

    df = pull_messages(args.count)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Pulled {len(df)} messages across {df['sender'].nunique()} unique senders.")
    print(f"Saved to {OUTPUT_PATH}")
