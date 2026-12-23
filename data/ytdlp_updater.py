"""
yt-dlp Updater Module
Keeps the installed yt-dlp current. YouTube changes break older yt-dlp
releases every few weeks, and a venv or Docker image never updates itself.

- ensure_ytdlp_updated(): throttled check (once per CHECK_INTERVAL) before a download
- force_ytdlp_update(): immediate check after a failed download

Downloads run yt-dlp as a subprocess (python -m yt_dlp), so an upgrade takes
effect on the next download without restarting the app.

Set YTDLP_AUTO_UPDATE=0 to disable.
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from importlib import metadata
from pathlib import Path
from typing import Optional, Tuple

from .output_manager import OutputManager

PYPI_URL = "https://pypi.org/pypi/yt-dlp/json"
PACKAGE_SPEC = "yt-dlp[default]"
CHECK_INTERVAL = 24 * 60 * 60  # seconds
PYPI_TIMEOUT = 5  # seconds
PIP_TIMEOUT = 300  # seconds

# The stamp lives in the Python environment being updated, so a fresh venv or
# a new container checks right away.
_STAMP_NAME = ".ytdlp_last_check"

# GUI handlers may download concurrently - only one pip run at a time.
_lock = threading.Lock()


def _is_enabled() -> bool:
    return os.environ.get("YTDLP_AUTO_UPDATE", "1").strip().lower() not in ("0", "false", "no", "off")


def _stamp_path() -> Path:
    prefix = Path(sys.prefix)
    if os.access(prefix, os.W_OK):
        return prefix / _STAMP_NAME
    return Path(tempfile.gettempdir()) / _STAMP_NAME


def _check_is_due() -> bool:
    try:
        return time.time() - _stamp_path().stat().st_mtime >= CHECK_INTERVAL
    except OSError:
        return True


def _touch_stamp() -> None:
    try:
        _stamp_path().touch()
    except OSError:
        pass


def _parse_version(version: str) -> Tuple[int, ...]:
    """Turn '2026.12.12' or '2026.12.6.1' into a comparable tuple."""
    parts = []
    for part in version.split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def get_installed_version() -> Optional[str]:
    try:
        return metadata.version("yt-dlp")
    except metadata.PackageNotFoundError:
        return None


def get_latest_version() -> Optional[str]:
    try:
        with urllib.request.urlopen(PYPI_URL, timeout=PYPI_TIMEOUT) as response:
            return json.load(response)["info"]["version"]
    except Exception:
        return None


def _upgrade(installed: str, latest: str) -> bool:
    OutputManager.info(f"Aktualizacja yt-dlp: {installed} -> {latest}...")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--upgrade", "--quiet",
             "--disable-pip-version-check", PACKAGE_SPEC],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=PIP_TIMEOUT,
        )
    except (subprocess.TimeoutExpired, OSError) as e:
        OutputManager.warning(f"Nie udało się zaktualizować yt-dlp: {e}")
        return False

    if result.returncode != 0:
        details = (result.stderr or result.stdout or "").strip().splitlines()
        OutputManager.warning(
            "Nie udało się zaktualizować yt-dlp"
            + (f": {details[-1]}" if details else "")
        )
        return False

    OutputManager.info(f"yt-dlp zaktualizowany do {get_installed_version() or latest}")
    return True


def _check_and_upgrade() -> bool:
    """Upgrade yt-dlp if PyPI has a newer release. Returns True if upgraded."""
    installed = get_installed_version()
    latest = get_latest_version()
    if not installed or not latest:
        # Offline or PyPI unreachable - try again next time, don't block the download
        return False

    _touch_stamp()
    if _parse_version(latest) <= _parse_version(installed):
        return False
    return _upgrade(installed, latest)


def ensure_ytdlp_updated() -> bool:
    """
    Check for a newer yt-dlp at most once per CHECK_INTERVAL and install it.

    Never raises - a failed check only prints a warning.

    Returns:
        True if yt-dlp was upgraded
    """
    if not _is_enabled():
        return False
    with _lock:
        if not _check_is_due():
            return False
        return _check_and_upgrade()


def force_ytdlp_update() -> bool:
    """
    Check for a newer yt-dlp right away, ignoring the check interval.

    Meant for a failed download: if an upgrade happened, retrying is worth it.

    Returns:
        True if yt-dlp was upgraded
    """
    if not _is_enabled():
        return False
    with _lock:
        return _check_and_upgrade()
