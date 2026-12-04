"""Optional YouTube Shorts & Instagram Reels poster for O:\\drama-auto-studio."""

import json
from pathlib import Path
import urllib.parse
import urllib.request

import studio_config

SOCIAL_CFG = studio_config.CONFIG_DIR / "social_config.json"


def upload_episode(video_path: Path, title: str, description: str, tags: list[str]) -> dict:
    if not SOCIAL_CFG.exists():
        return {
            "youtube": {"status": "skipped", "reason": "No config/social_config.json found"},
            "instagram": {"status": "skipped", "reason": "No config/social_config.json found"},
        }
    cfg = json.loads(SOCIAL_CFG.read_text(encoding="utf-8"))
    results = {}

    yt = cfg.get("youtube", {})
    if yt.get("enabled"):
        try:
            from google.oauth2.credentials import Credentials
            from google_auth_oauthlib.flow import InstalledAppFlow
            from google.auth.transport.requests import Request
            from googleapiclient.discovery import build
            from googleapiclient.http import MediaFileUpload

            scopes = ["https://www.googleapis.com/auth/youtube.upload"]
            secrets_file = Path(yt.get("client_secrets_file", ""))
            token_file = Path(yt.get("token_file", studio_config.CONFIG_DIR / "youtube_token.json"))
            if not secrets_file.exists():
                results["youtube"] = {"status": "skipped", "reason": f"Missing {secrets_file}"}
            else:
                creds = Credentials.from_authorized_user_file(str(token_file), scopes) if token_file.exists() else None
                if not creds or not creds.valid:
                    if creds and creds.expired and creds.refresh_token:
                        creds.refresh(Request())
                    else:
                        creds = InstalledAppFlow.from_client_secrets_file(str(secrets_file), scopes).run_local_server(port=0)
                    token_file.write_text(creds.to_json(), encoding="utf-8")
                youtube = build("youtube", "v3", credentials=creds)
                body = {
                    "snippet": {"title": title[:95], "description": description, "tags": tags, "categoryId": "24"},
                    "status": {"privacyStatus": yt.get("privacy_status", "private"), "selfDeclaredMadeForKids": False},
                }
                req = youtube.videos().insert(
                    part="snippet,status",
                    body=body,
                    media_body=MediaFileUpload(str(video_path), chunksize=-1, resumable=True, mimetype="video/mp4"),
                )
                resp = None
                while resp is None:
                    _, resp = req.next_chunk()
                results["youtube"] = {"status": "uploaded", "video_id": resp.get("id")}
        except Exception as exc:
            results["youtube"] = {"status": "error", "reason": str(exc)}
    else:
        results["youtube"] = {"status": "skipped", "reason": "YouTube disabled"}

    ig = cfg.get("instagram", {})
    if ig.get("enabled") and ig.get("ig_user_id") and ig.get("access_token") and ig.get("public_base_url"):
        try:
            video_url = f"{ig['public_base_url'].rstrip('/')}/{video_path.name}"
            params = urllib.parse.urlencode(
                {"media_type": "REELS", "video_url": video_url, "caption": f"{title}\n\n{description}", "access_token": ig["access_token"]}
            ).encode("utf-8")
            with urllib.request.urlopen(urllib.request.Request(f"https://graph.facebook.com/v20.0/{ig['ig_user_id']}/media", data=params), timeout=30) as r:
                cid = json.loads(r.read().decode("utf-8"))["id"]
            pub = urllib.parse.urlencode({"creation_id": cid, "access_token": ig["access_token"]}).encode("utf-8")
            with urllib.request.urlopen(urllib.request.Request(f"https://graph.facebook.com/v20.0/{ig['ig_user_id']}/media_publish", data=pub), timeout=30) as r:
                mid = json.loads(r.read().decode("utf-8")).get("id")
            results["instagram"] = {"status": "uploaded", "media_id": mid}
        except Exception as exc:
            results["instagram"] = {"status": "error", "reason": str(exc)}
    else:
        results["instagram"] = {"status": "skipped", "reason": "Instagram disabled/unconfigured"}

    return results
