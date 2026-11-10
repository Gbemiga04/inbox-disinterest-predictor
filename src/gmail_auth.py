"""Gmail API OAuth helper. Run standalone once to complete the browser consent flow."""

import os

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
CREDENTIALS_PATH = "credentials.json"
TOKEN_PATH = "token.json"


def get_credentials() -> Credentials:
    creds = None
    if os.path.exists(TOKEN_PATH):
        creds = Credentials.from_authorized_user_file(TOKEN_PATH, SCOPES)

    if not creds or not creds.valid:
        refreshed = False
        if creds and creds.expired and creds.refresh_token:
            # Apps in "Testing" publishing status get refresh tokens that Google
            # revokes after 7 days (invalid_grant); fall back to the browser flow.
            try:
                creds.refresh(Request())
                refreshed = True
            except RefreshError:
                print("Saved token was revoked or expired; opening browser to re-authenticate.")
        if not refreshed:
            flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_PATH, SCOPES)
            creds = flow.run_local_server(port=0)
        with open(TOKEN_PATH, "w") as token_file:
            token_file.write(creds.to_json())

    return creds


if __name__ == "__main__":
    get_credentials()
    print(f"Authenticated. Token cached at {TOKEN_PATH}.")
