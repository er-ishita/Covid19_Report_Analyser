"""Download trained model weights at startup from a URL.

The deployed backend (Render/Docker) does not ship the .pth files in the image,
so it fetches them on first load. Supports:

  * Direct URLs (plain HTTP GET, e.g. GitHub release assets, S3, etc.)
  * Google Drive share links (`/file/d/<ID>/view...`) — handled with the
    two-step "confirm" handshake that Google requires for large files.

Uses only the standard library (urllib + http.cookiejar), no extra deps.
"""

import http.cookiejar
import os
import re
import urllib.request

CHUNK = 1 << 20  # 1 MiB


def _extract_file_id(url):
    m = re.search(r"/d/([A-Za-z0-9_-]{10,})", url)
    if m:
        return m.group(1)
    m = re.search(r"[?&]id=([A-Za-z0-9_-]{10,})", url)
    if m:
        return m.group(1)
    raise ValueError(f"Could not extract a Google Drive file id from URL: {url}")


def _download_direct(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "covid19-report-analyser"})
    with urllib.request.urlopen(req, timeout=300) as src, open(dest, "wb") as out:
        while True:
            chunk = src.read(CHUNK)
            if not chunk:
                break
            out.write(chunk)


def _download_gdrive(url, dest):
    file_id = _extract_file_id(url)

    # 1) First request lands on the "virus scan warning" page for large files.
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )
    opener.addheaders = [("User-Agent", "covid19-report-analyser")]
    with opener.open(
        f"https://drive.google.com/uc?export=download&id={file_id}", timeout=60
    ) as resp:
        html = resp.read().decode("utf-8", "ignore")

    confirm = re.search(r'name="confirm"\s+value="([^"]+)"', html)
    uuid = re.search(r'name="uuid"\s+value="([^"]+)"', html)

    if not confirm or not uuid:
        # Not the warning page — maybe the raw file came straight back.
        # Try the usercontent endpoint without the tokens.
        durl = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    else:
        durl = (
            f"https://drive.usercontent.google.com/download?id={file_id}"
            f"&export=download&confirm={confirm.group(1)}&uuid={uuid.group(1)}"
        )

    with opener.open(durl, timeout=600) as src, open(dest, "wb") as out:
        while True:
            chunk = src.read(CHUNK)
            if not chunk:
                break
            out.write(chunk)

    # Guard against downloading an HTML error page instead of the file.
    if os.path.getsize(dest) < 1_000_000:
        with open(dest, "rb") as f:
            head = f.read(8)
        if head.startswith(b"<") or head.startswith(b"<!DO"):
            raise RuntimeError(
                f"Downloaded file looks like an HTML page, not model weights: {url}"
            )


def download_weight(url, dest):
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    if "drive.google.com" in url or "drive.usercontent.google.com" in url:
        _download_gdrive(url, dest)
    else:
        _download_direct(url, dest)
    return dest


def ensure_weight(path, url):
    """Return True if the weight file exists locally (or was just downloaded)."""
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return True
    if not url:
        return False
    download_weight(url, path)
    return os.path.exists(path) and os.path.getsize(path) > 1_000_000
