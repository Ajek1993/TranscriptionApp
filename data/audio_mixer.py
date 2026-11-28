#!/usr/bin/env python3
"""
Audio Mixer Module

This module provides functionality for mixing audio tracks and creating final video outputs:
- Mix original audio with TTS audio tracks
- Create dubbed videos by combining video with mixed audio
- Burn subtitles into video files

All functions use ffmpeg for audio/video processing.
"""

import os
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Tuple

from .utils import run_cmd
from .audio_processor import probe_first_stream
from .command_builders import (
    build_ffmpeg_video_merge_cmd,
    build_ffmpeg_subtitle_burn_cmd,
    build_ffprobe_audio_info_cmd,
    build_nvenc_probe_cmd
)


@lru_cache(maxsize=1)
def nvenc_available() -> bool:
    """
    True when ffmpeg can encode H.264 on the NVIDIA GPU (checked once per process).

    Listing the encoder is not enough - builds ship h264_nvenc even without a
    GPU or with a too-old driver - so a one-frame test encode decides.
    Set TRANSCRIBE_DISABLE_NVENC=1 to force the CPU encoder.
    """
    if os.environ.get("TRANSCRIBE_DISABLE_NVENC") == "1":
        return False
    try:
        return run_cmd(build_nvenc_probe_cmd(), timeout=30).returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def mix_audio_tracks(
    original_audio_path: str,
    tts_audio_path: str,
    output_path: str,
    original_volume: float = 0.5,
    tts_volume: float = 1.0
) -> Tuple[bool, str]:
    """
    Mix original and TTS audio in a single ffmpeg pass (no amix, no AGC).

    Args:
        original_audio_path: Path to original audio file
        tts_audio_path: Path to TTS audio file
        output_path: Path to save mixed audio
        original_volume: Volume multiplier for original audio (default: 0.3)
        tts_volume: Volume multiplier for TTS audio (default: 1.0)

    Returns:
        Tuple of (success: bool, message: str)
    """
    try:
        # One graph instead of three ffmpeg runs with two temp WAVs. Each input
        # is brought to 44.1 kHz stereo (mono upmixes at -3 dB, exactly like
        # -ac 2), scaled, then summed with amerge + pan - pure addition, no AGC.
        # The original is padded with silence: amerge stops at its shortest
        # input, and a dub that ran past the end of the original (accumulated
        # shift) used to lose its last lines. The TTS track is never shorter
        # than the original, so it now sets the length; muxing into video
        # still ends with the picture (-shortest).
        stereo = "aresample=44100,aformat=channel_layouts=stereo"
        filter_graph = (
            f"[0:a]{stereo},volume={original_volume},apad[orig];"
            f"[1:a]{stereo},volume={tts_volume}[tts];"
            "[orig][tts]amerge=inputs=2[merged];"
            "[merged]pan=stereo|c0=c0+c2|c1=c1+c3[out]"
        )
        cmd = [
            'ffmpeg', '-y',
            '-i', str(original_audio_path),
            '-i', str(tts_audio_path),
            '-filter_complex', filter_graph,
            '-map', '[out]',
            '-ar', '44100',
            '-ac', '2',
            '-c:a', 'pcm_s16le',
            str(output_path)
        ]

        print(f"Mixowanie ścieżek audio (oryginał {original_volume}, TTS {tts_volume})...")
        result = run_cmd(cmd, timeout=1800)

        if result.returncode != 0:
            return False, f"Błąd ffmpeg przy mixowaniu audio: {result.stderr}"

        if not Path(output_path).exists():
            return False, f"Błąd: Plik zmixowanego audio nie został utworzony: {output_path}"

        return True, f"Audio zmixowane: {output_path}"

    except subprocess.TimeoutExpired:
        return False, "Błąd: Mixowanie audio przerwane (timeout)"
    except Exception as e:
        return False, f"Błąd przy mixowaniu audio: {str(e)}"


def create_dubbed_video(
    original_video_path: str,
    mixed_audio_path: str,
    output_video_path: str,
    audio_bitrate: str = '320k'
) -> Tuple[bool, str]:
    """
    Create final dubbed video by combining original video with mixed audio.

    Args:
        original_video_path: Path to original video file
        mixed_audio_path: Path to mixed audio (original + TTS)
        output_video_path: Path to save dubbed video
        audio_bitrate: Audio bitrate for AAC encoding (default: 320k)

    Returns:
        Tuple of (success: bool, message: str)
    """
    try:
        print(f"Tworzenie wideo z dubbingiem...")
        print(f"  Wideo źródłowe: {original_video_path}")
        print(f"  Audio: {mixed_audio_path}")
        print(f"  Wyjście: {output_video_path}")

        cmd = build_ffmpeg_video_merge_cmd(original_video_path, mixed_audio_path, output_video_path, audio_bitrate)
        result = run_cmd(cmd, timeout=1800)

        if result.returncode != 0:
            print(f"FFmpeg error: {result.stderr}")
            return False, f"Błąd ffmpeg przy tworzeniu wideo z dubbingiem: {result.stderr}"

        if not Path(output_video_path).exists():
            print(f"Plik nie istnieje po FFmpeg: {output_video_path}")
            return False, f"Błąd: Wideo z dubbingiem nie zostało utworzone: {output_video_path}"

        print(f"Wideo utworzone pomyślnie: {output_video_path}")
        return True, f"Wideo z dubbingiem utworzone: {output_video_path}"

    except subprocess.TimeoutExpired:
        return False, "Błąd: Tworzenie wideo przerwane (timeout)"
    except Exception as e:
        return False, f"Błąd przy tworzeniu wideo: {str(e)}"


def burn_subtitles_to_video(
    video_path: str,
    subtitle_path: str,
    output_path: str,
    subtitle_style: str = "FontName=Arial,FontSize=16,PrimaryColour=&H00FFFFFF,BackColour=&H80000000,BorderStyle=4,Outline=0,Shadow=0,MarginV=20",
    audio_bitrate: str = '320k'
) -> Tuple[bool, str]:
    """
    Burn (hardcode) subtitles into video permanently.

    Supports both SRT and ASS subtitle formats:
    - SRT files use the provided subtitle_style parameter
    - ASS files preserve their internal style definitions

    Args:
        video_path: Path to input video file
        subtitle_path: Path to subtitle file (.srt or .ass)
        output_path: Path to save output video with burned subtitles
        subtitle_style: ASS subtitle style string (only applied to SRT files)
        audio_bitrate: Audio bitrate for AAC encoding (default: 320k)

    Returns:
        Tuple of (success: bool, message: str)
    """
    try:
        # Validate inputs
        if not Path(video_path).exists():
            return False, f"Błąd: Plik wideo nie istnieje: {video_path}"

        if not Path(subtitle_path).exists():
            return False, f"Błąd: Plik napisów nie istnieje: {subtitle_path}"

        print(f"Wgrywanie napisów do wideo...")
        print(f"Wideo: {video_path}")
        print(f"Napisy: {subtitle_path}")

        # AAC source (YouTube downloads, dubbed videos) is copied untouched -
        # re-encoding it only costs time and a generation of quality
        copy_audio = probe_first_stream(build_ffprobe_audio_info_cmd(video_path)).get("codec_name") == "aac"
        encoder = "h264_nvenc" if nvenc_available() else "libx264"
        print(f"Enkoder wideo: {encoder}" + (", audio: kopia" if copy_audio else ""))

        cmd = build_ffmpeg_subtitle_burn_cmd(
            video_path, subtitle_path, output_path, subtitle_style, audio_bitrate,
            video_encoder=encoder, copy_audio=copy_audio
        )
        result = run_cmd(cmd, timeout=3600)

        if result.returncode != 0 and encoder == "h264_nvenc":
            # e.g. GPU busy with another session or an unsupported input format
            print("NVENC nie powiódł się - ponawiam z libx264...")
            cmd = build_ffmpeg_subtitle_burn_cmd(
                video_path, subtitle_path, output_path, subtitle_style, audio_bitrate,
                video_encoder="libx264", copy_audio=copy_audio
            )
            result = run_cmd(cmd, timeout=3600)

        if result.returncode != 0:
            return False, f"Błąd ffmpeg przy wgrywaniu napisów: {result.stderr}"

        if not Path(output_path).exists():
            return False, f"Błąd: Wideo z napisami nie zostało utworzone: {output_path}"

        return True, f"Napisy wgrane do wideo: {output_path}"

    except subprocess.TimeoutExpired:
        return False, "Błąd: Wgrywanie napisów przerwane (timeout)"
    except Exception as e:
        return False, f"Błąd przy wgrywaniu napisów: {str(e)}"
