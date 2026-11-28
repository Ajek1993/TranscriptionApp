"""
Utilities Module
General utility functions for cleanup and maintenance.
"""

import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import List, Optional


def run_cmd(cmd: List[str], timeout: Optional[float] = None,
            check: bool = False) -> subprocess.CompletedProcess:
    """
    Run an external tool (ffmpeg, ffprobe, yt-dlp) and capture its output as text.

    Output is decoded as UTF-8 explicitly. With plain text=True Windows falls
    back to the ANSI codepage (cp1250), and ffmpeg echoing a UTF-8 file name
    with bytes outside that codepage kills the reader thread - stderr then
    comes back as None and real ffmpeg errors are lost.
    """
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=check
    )


# Diarization marks each segment as `[SPEAKER_00] text`. The marker is working
# data - it tells the LLM who is speaking so it can pick the right grammatical
# gender - and must never reach a finished subtitle file or the TTS engine.
SPEAKER_MARKER_PATTERN = re.compile(r'\[SPEAKER_\d+\]\s*')


def strip_speaker_markers(text: str) -> str:
    """
    Remove every [SPEAKER_XX] marker from a subtitle line.

    Not anchored to the start: merging segments for narrator mode can leave
    markers in the middle of a joined line.
    """
    if not text:
        return ""
    return SPEAKER_MARKER_PATTERN.sub('', text).strip()


def cleanup_temp_files(temp_dir: str, retries: int = 3, delay: float = 0.2) -> None:
    """
    Clean up temporary files and directories with retry mechanism for Windows file locks.

    Args:
        temp_dir: Path to the temporary directory to remove
        retries: Number of retry attempts (default: 3)
        delay: Delay between retries in seconds (default: 0.2)
    """
    if not temp_dir or not Path(temp_dir).exists():
        return

    for attempt in range(retries):
        try:
            shutil.rmtree(temp_dir)
            print(f"Pliki tymczasowe usunięte: {temp_dir}")
            return
        except PermissionError as e:
            if attempt < retries - 1:
                # Wait a bit for Windows to release file locks
                time.sleep(delay)
            else:
                print(f"Ostrzeżenie: Nie można usunąć plików tymczasowych: {temp_dir}")
                print(f"Błąd: {e}")
                print("Możesz usunąć je ręcznie później.")
        except Exception as e:
            print(f"Ostrzeżenie: Błąd przy usuwaniu plików tymczasowych: {e}")
            return
