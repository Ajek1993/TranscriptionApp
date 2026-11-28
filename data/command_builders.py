"""
Command Builders Module
Builds command-line arguments for ffmpeg, ffprobe, and yt-dlp.
"""

import sys
from pathlib import Path

# Run yt-dlp through the current interpreter - console-script launchers break
# when a venv is moved, and this always matches the installed yt_dlp package.
YTDLP_BASE_CMD = [sys.executable, '-m', 'yt_dlp']

# YouTube needs a JS runtime to solve player challenges. deno is yt-dlp's
# default; node is enabled as a fallback (missing runtimes are skipped).
YTDLP_JS_RUNTIMES = ['deno', 'node']

# Seconds without data before a stalled connection is abandoned
YTDLP_SOCKET_TIMEOUT = 30


def build_ytdlp_common_args() -> list:
    """Build yt-dlp arguments shared by all YouTube download commands."""
    # No player_client override: yt-dlp's defaults track YouTube changes,
    # while pinned clients (e.g. android_vr) start demanding PO Tokens.
    # --no-playlist: links like watch?v=X&list=RD... must fetch only video X,
    # not crawl the whole (possibly endless) mix.
    args = ['--no-playlist', '--socket-timeout', str(YTDLP_SOCKET_TIMEOUT)]
    for runtime in YTDLP_JS_RUNTIMES:
        args += ['--js-runtimes', runtime]
    return args


def build_ytdlp_api_opts() -> dict:
    """Build yt_dlp.YoutubeDL options matching build_ytdlp_common_args."""
    return {
        'noplaylist': True,
        'socket_timeout': YTDLP_SOCKET_TIMEOUT,
        'js_runtimes': {runtime: {} for runtime in YTDLP_JS_RUNTIMES},
    }


def build_ffprobe_audio_info_cmd(file_path: str) -> list:
    """
    Build ffprobe command to get audio info (codec, channels, sample_rate) as JSON.

    JSON, not bare values: ffprobe prints fields in its own internal order,
    not the order given in -show_entries, so positional parsing mixes them up.
    """
    return [
        'ffprobe', '-v', 'error', '-select_streams', 'a:0',
        '-show_entries', 'stream=codec_name,channels,sample_rate',
        '-of', 'json',
        str(file_path)
    ]


def build_ffprobe_video_info_cmd(file_path: str) -> list:
    """Build ffprobe command to get video info (width, height, codec) as JSON."""
    return [
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,codec_name',
        '-of', 'json',
        str(file_path)
    ]


def build_ffprobe_audio_streams_cmd(file_path: str) -> list:
    """Build ffprobe command to list all audio streams with language tags (JSON)."""
    return [
        'ffprobe', '-v', 'error',
        '-select_streams', 'a',
        '-show_entries', 'stream=index,codec_name,channels,bit_rate:stream_tags=language,title',
        '-of', 'json',
        str(file_path)
    ]


def build_ffprobe_duration_cmd(file_path: str) -> list:
    """Build ffprobe command to get file duration."""
    return [
        'ffprobe', '-v', 'error',
        '-show_entries', 'format=duration',
        '-of', 'default=noprint_wrappers=1:nokey=1',
        str(file_path)
    ]


def build_ffmpeg_audio_extraction_cmd(
    input_path: str,
    output_path: str,
    sample_rate: int = 16000,
    channels: int = 1,
    high_quality: bool = False,
    audio_stream_index: int = 0
) -> list:
    """
    Build ffmpeg command to extract audio as WAV.

    Args:
        input_path: Path to input video/audio file
        output_path: Path to output WAV file
        sample_rate: Sample rate in Hz (default: 16000 for transcription)
        channels: Number of audio channels (default: 1 for mono)
        high_quality: If True, extract in high quality (stereo, 48kHz, 24-bit)
                     for final video output. If False, extract in low quality
                     (mono, 16kHz, 16-bit) for Whisper transcription.
        audio_stream_index: Audio-relative stream index to extract (0 = first
                     audio track). Passed to ffmpeg as `-map 0:a:<index>`.
                     Without an explicit -map, ffmpeg picks whichever track
                     carries the `default` disposition, falling back to the one
                     with the most channels. On movie rips both rules tend to
                     land on a dubbed 5.1 track rather than the original.

    Returns:
        List of command arguments for ffmpeg
    """
    stream_map = ['-map', f'0:a:{int(audio_stream_index)}']

    if high_quality:
        # High quality for final video output - preserve original quality
        return [
            'ffmpeg',
            '-i', str(input_path),
            *stream_map,
            '-vn',  # No video
            '-acodec', 'pcm_s24le',  # PCM 24-bit
            '-ar', '48000',  # 48kHz sample rate
            '-ac', '2',  # Stereo
            '-y',  # Overwrite output
            str(output_path)
        ]
    else:
        # Low quality for Whisper transcription - faster and sufficient
        return [
            'ffmpeg',
            '-i', str(input_path),
            *stream_map,
            '-vn',  # No video
            '-acodec', 'pcm_s16le',  # PCM 16-bit
            '-ar', str(sample_rate),  # Sample rate
            '-ac', str(channels),  # Channels
            '-y',  # Overwrite output
            str(output_path)
        ]


def build_ffmpeg_audio_split_cmd(
    input_path: str,
    output_path: str,
    start_time: int,
    duration: int
) -> list:
    """Build ffmpeg command to split audio into chunks."""
    return [
        'ffmpeg',
        '-i', str(input_path),
        '-ss', str(start_time),
        '-t', str(duration),
        '-acodec', 'pcm_s16le',
        '-ar', '16000',
        '-ac', '1',
        '-y',
        str(output_path)
    ]


def build_ffmpeg_video_merge_cmd(
    video_path: str,
    audio_path: str,
    output_path: str,
    audio_bitrate: str = '320k'
) -> list:
    """
    Build ffmpeg command to merge video with audio track.

    Args:
        video_path: Path to input video file
        audio_path: Path to input audio file
        output_path: Path to output video file
        audio_bitrate: Audio bitrate for AAC encoding (default: 320k for high quality)

    Returns:
        List of command arguments for ffmpeg
    """
    return [
        'ffmpeg', '-y',
        '-i', str(video_path),
        '-i', str(audio_path),
        '-map', '0:v:0',
        '-map', '1:a:0',
        '-c:v', 'copy',
        '-c:a', 'aac',
        '-b:a', audio_bitrate,
        '-shortest',
        str(output_path)
    ]


# Video encoder settings for burning subtitles. NVENC CQ 29 was picked to match
# x264 CRF 23: on a 1080p AV1 test clip SSIM 0.9846 vs 0.9840 at a similar file
# size (CQ 23 gave 2.3x larger files). yuv420p because h264_nvenc cannot take
# 10-bit (AV1/HDR) frames.
VIDEO_ENCODER_ARGS = {
    'libx264': ['-c:v', 'libx264', '-preset', 'medium', '-crf', '23'],
    'h264_nvenc': ['-c:v', 'h264_nvenc', '-preset', 'p5', '-rc', 'vbr',
                   '-cq', '29', '-b:v', '0', '-pix_fmt', 'yuv420p'],
}


def build_nvenc_probe_cmd() -> list:
    """Build a one-frame h264_nvenc test encode (fails without a usable NVIDIA GPU/driver)."""
    return [
        'ffmpeg', '-hide_banner', '-loglevel', 'error',
        '-f', 'lavfi', '-i', 'color=black:s=256x256:d=0.1',
        '-frames:v', '1', *VIDEO_ENCODER_ARGS['h264_nvenc'],
        '-f', 'null', '-'
    ]


def build_ffmpeg_subtitle_burn_cmd(
    video_path: str,
    subtitle_path: str,
    output_path: str,
    subtitle_style: str,
    audio_bitrate: str = '320k',
    video_encoder: str = 'libx264',
    copy_audio: bool = False
) -> list:
    """
    Build ffmpeg command to burn subtitles into video.

    Supports both SRT and ASS subtitle formats:
    - SRT files: Applies force_style parameter for custom styling
    - ASS files: Preserves internal style definitions (no force_style)

    Args:
        video_path: Path to input video file
        subtitle_path: Path to subtitle file (.srt or .ass)
        output_path: Path to output video file
        subtitle_style: ASS style string (only applied to SRT files)
        audio_bitrate: Audio bitrate for AAC encoding (default: 320k)
        video_encoder: Key of VIDEO_ENCODER_ARGS ('libx264' or 'h264_nvenc')
        copy_audio: Copy the audio stream as-is (source already AAC) instead of re-encoding

    Returns:
        List of command arguments for ffmpeg
    """
    # Convert paths to absolute and escape for ffmpeg
    subtitle_path_abs = str(Path(subtitle_path).resolve())
    subtitle_path_filter = subtitle_path_abs.replace('\\', '/').replace(':', '\\:')

    # Detect file type and build appropriate filter
    file_extension = Path(subtitle_path).suffix.lower()

    if file_extension == '.ass':
        # ASS files: Use internal styles (no force_style)
        subtitles_filter = f"subtitles='{subtitle_path_filter}':charenc=UTF-8"
    else:
        # SRT files (or unknown): Apply custom style
        subtitles_filter = f"subtitles='{subtitle_path_filter}':force_style='{subtitle_style}':charenc=UTF-8"

    return [
        'ffmpeg', '-y',
        '-i', str(Path(video_path).resolve()),
        '-vf', subtitles_filter,
        *VIDEO_ENCODER_ARGS[video_encoder],
        *(['-c:a', 'copy'] if copy_audio else ['-c:a', 'aac', '-b:a', audio_bitrate]),
        str(output_path)
    ]


def build_ytdlp_audio_format_selector(audio_lang: str = None) -> str:
    """
    Build a yt-dlp format selector that avoids YouTube's dubbed audio tracks.

    YouTube serves multiple audio tracks (AI auto-dubbing) on a growing number
    of videos. A plain `bestaudio` selector can land on a dub, which then gets
    transcribed instead of the original speech.

    Args:
        audio_lang: ISO code of a specific track to force, or None for original
    """
    if audio_lang and audio_lang != "auto":
        preferred = f'ba[language^={audio_lang}]/'
    else:
        preferred = ''

    return (
        f'{preferred}'
        'ba[format_note*=original][ext=m4a]/'
        'ba[format_note*=original]/'
        'bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio/best'
    )


def build_ytdlp_audio_download_cmd(url: str, output_file: str, audio_lang: str = None) -> list:
    """Build yt-dlp command to download audio only (2026 YouTube compatible)."""
    return [
        *YTDLP_BASE_CMD,
        '-f', build_ytdlp_audio_format_selector(audio_lang),
        '-x',
        '--audio-format', 'wav',
        '--audio-quality', '0',
        '--restrict-filenames',
        '--no-progress',
        *build_ytdlp_common_args(),
        '-o', str(output_file),
        url
    ]


def build_ytdlp_video_download_cmd(
    url: str,
    output_file: str,
    quality: str = "1080",
    audio_lang: str = None
) -> list:
    """Build yt-dlp command to download video (2026 YouTube compatible)."""
    # Keep the audio track consistent with build_ytdlp_audio_download_cmd -
    # otherwise subtitles made from one track get muxed against another.
    audio = build_ytdlp_audio_format_selector(audio_lang)
    format_str = (
        f"bestvideo[height<={quality}][ext=mp4]+({audio})/"
        f"bestvideo[height<={quality}]+({audio})/"
        f"best[height<={quality}]/best"
    )

    return [
        *YTDLP_BASE_CMD,
        '-f', format_str,
        '--merge-output-format', 'mp4',
        '--restrict-filenames',
        '--no-progress',
        *build_ytdlp_common_args(),
        '-o', str(output_file),
        url
    ]
