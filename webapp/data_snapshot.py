"""Download the nightly prebuilt data so the hosted site starts fast.

A GitHub Action (.github/workflows/data-snapshot.yml) runs scripts/build_data_snapshot.py every
night and publishes nba-data.tar.gz, nfl-data.tar.gz and manifest.json to the `data-latest`
release. The hosted app unpacks those into the same cache folders the loaders already use
(nba/data and nfl/data/nflverse), so no prediction or simulation code changes. If the release is
missing or GitHub is down, the app falls back to its own downloads, exactly like running locally.
"""
from pathlib import Path
import io
import json
import os
import tarfile
import threading
import time
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
REPO = os.environ.get("DATA_SNAPSHOT_REPO", "nickxyz0/nba-nfl-simulations")
TAG = "data-latest"
BASE_URL = f"https://github.com/{REPO}/releases/download/{TAG}/"
# Where each archive unpacks. Archive members are stored relative to the repository root.
TARGETS = {"nba": REPO_ROOT / "nba" / "data", "nfl": REPO_ROOT / "nfl" / "data" / "nflverse"}
CHECK_EVERY = 3 * 3600  # seconds between manifest checks per sport
_lock = threading.Lock()
_last_check = {}


def _get(url, timeout):
    request = urllib.request.Request(url, headers={"User-Agent": "sports-sim-site"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _stamp_path(sport):
    return TARGETS[sport] / ".snapshot.json"


def _local_built_at(sport):
    try:
        return json.loads(_stamp_path(sport).read_text())["built_at"]
    except (OSError, ValueError, KeyError):
        return ""


def _safe_members(archive, root):
    root = root.resolve()
    for member in archive.getmembers():
        target = (root / member.name).resolve()
        if not (member.isfile() or member.isdir()) or not str(target).startswith(str(root) + os.sep):
            continue  # skip links and anything that would land outside the repository
        yield member


def ensure(sport, force=False):
    """Bring this sport's cache up to the latest snapshot. Returns a short status string."""
    with _lock:
        now = time.time()
        if not force and now - _last_check.get(sport, 0) < CHECK_EVERY:
            return "checked recently"
        _last_check[sport] = now
        try:
            manifest = json.loads(_get(BASE_URL + "manifest.json", timeout=20))
        except Exception as exc:  # no snapshot published yet, or GitHub unreachable
            return f"no snapshot ({type(exc).__name__})"
        built_at = manifest.get(sport, {}).get("built_at", "")
        if not built_at or built_at <= _local_built_at(sport):
            return "up to date"
        payload = _get(BASE_URL + f"{sport}-data.tar.gz", timeout=600)
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
            for member in _safe_members(archive, REPO_ROOT):
                destination = REPO_ROOT / member.name
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_name(destination.name + ".snapshot")
                with archive.extractfile(member) as source, temporary.open("wb") as handle:
                    handle.write(source.read())
                os.utime(temporary, (member.mtime, member.mtime))
                temporary.replace(destination)  # atomic, so a running session never reads half a file
        TARGETS[sport].mkdir(parents=True, exist_ok=True)
        _stamp_path(sport).write_text(json.dumps({"built_at": built_at}))
        return f"updated to {built_at}"
