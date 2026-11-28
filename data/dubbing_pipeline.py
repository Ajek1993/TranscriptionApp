#!/usr/bin/env python3
"""
Dubbing Pipeline Module

The TTS part of dubbing shared by the CLI (transcribe.py) and the GUI
(data/gui/handlers.py): generate TTS per segment, fit it onto the timeline,
assemble one TTS track and mix it with the original audio. What happens with
the mixed audio afterwards (WAV output, muxing into video, burning subtitles)
stays with each caller.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from .audio_mixer import mix_audio_tracks
from .audio_processor import get_audio_duration_ms
from .segment_processor import (
    fill_timestamp_gaps,
    merge_segments_for_narrator,
    split_long_segments
)
from .tts_generator import (
    create_tts_audio_track,
    generate_tts_segments,
    smart_adjust_timestamps
)


@dataclass
class TTSOptions:
    engine: str = "edge"
    voice: str = "pl-PL-MarekNeural"
    coqui_model: Optional[str] = None
    coqui_speaker: Optional[str] = None
    # Reference audio for XTTS voice cloning
    speaker_wav: Optional[str] = None
    target_language: str = "pl"


@dataclass
class DubSegmentOptions:
    """How subtitle lines are regrouped for the voice-over (subtitles stay untouched)."""
    # Narrator mode: join lines separated by at most merge_gap_ms into one read
    narrator_mode: bool = False
    merge_gap_ms: int = 300
    # Precise mode: split lines longer than this (by sentences, else by words)
    max_segment_duration_ms: int = 10000
    max_segment_words: int = 15
    # Optionally stretch each line's slot over a short following pause
    fill_gaps: bool = False
    max_gap_fill_ms: int = 2000
    min_pause_ms: int = 300


def prepare_dub_segments(
    segments: List[Tuple[int, int, str]],
    options: DubSegmentOptions,
    log: Callable[[str], None] = print
) -> List[Tuple[int, int, str]]:
    """
    Regroup subtitle segments into the units the TTS reads.

    Only the dub uses the result - subtitles are already timed to the picture,
    so merging/splitting them would only make them worse.
    """
    count = len(segments)
    if options.narrator_mode:
        segments = merge_segments_for_narrator(segments, max_gap_to_merge_ms=options.merge_gap_ms)
        log(f"Tryb lektora (merge gap {options.merge_gap_ms}ms): {count} → {len(segments)} segmentów")
    else:
        segments = split_long_segments(
            segments,
            max_duration_ms=options.max_segment_duration_ms,
            max_words=options.max_segment_words
        )
        if len(segments) != count:
            log(f"Podzielono długie segmenty (>{options.max_segment_duration_ms // 1000}s lub "
                f">{options.max_segment_words} słów): {count} → {len(segments)}")

    if options.fill_gaps:
        segments = fill_timestamp_gaps(
            segments,
            max_gap_to_fill_ms=options.max_gap_fill_ms,
            min_pause_ms=options.min_pause_ms
        )
        log(f"Wypełniono luki do {options.max_gap_fill_ms}ms (pauza min. {options.min_pause_ms}ms)")

    return segments


@dataclass
class DubbingResult:
    success: bool
    message: str
    mixed_audio_path: str = ""
    total_shift_ms: int = 0
    # Intermediate files/dirs the caller may delete once it is done
    temp_paths: List[Path] = field(default_factory=list)


def run_dubbing_stage(
    segments: List[Tuple[int, int, str]],
    original_audio_path: str,
    tts_dir: str,
    tts_track_path: str,
    mixed_audio_path: str,
    tts: TTSOptions,
    original_volume: float,
    tts_volume: float,
    log: Callable[[str], None] = print,
    on_step: Callable[[float, str], None] = lambda fraction, desc: None
) -> DubbingResult:
    """
    Turn subtitle segments into an audio track mixed with the original audio.

    Args:
        segments: (start_ms, end_ms, text) in the dub language
        original_audio_path: Audio of the source the subtitles belong to
        tts_dir: Directory for per-segment TTS files
        tts_track_path: Where to write the assembled TTS track (WAV)
        mixed_audio_path: Where to write original + TTS mix (WAV)
        tts: TTS engine/voice settings
        original_volume: Volume multiplier for the original audio
        tts_volume: Volume multiplier for the TTS track
        log: Receives human-readable progress lines (print / GUI status)
        on_step: Receives (fraction, description) at each stage, for progress bars

    Returns:
        DubbingResult - on failure `message` holds the error
    """
    temp_paths: List[Path] = [Path(tts_dir), Path(tts_track_path)]

    def failed(message: str) -> DubbingResult:
        return DubbingResult(False, message, temp_paths=temp_paths)

    # Generate TTS for each segment
    on_step(0.3, "Generowanie TTS...")
    Path(tts_dir).mkdir(parents=True, exist_ok=True)
    success, message, tts_files = generate_tts_segments(
        segments,
        str(tts_dir),
        voice=tts.voice,
        engine=tts.engine,
        coqui_model=tts.coqui_model,
        coqui_speaker=tts.coqui_speaker,
        speaker_wav=tts.speaker_wav,
        target_language=tts.target_language
    )
    if not success:
        return failed(message)
    log(message)

    # Smart Timestamp Adjustment - oblicz adjusted timestamps z inteligentnymi algorytmami
    on_step(0.5, "Przygotowanie timestampów TTS...")
    log("Obliczanie inteligentnych przesunięć timestampów (smart mode)...")
    segment_timings = smart_adjust_timestamps(tts_files, recovery_mode="aggressive")

    # Shift left at the end extends the track; the largest shift is what the
    # viewer notices as the dub lagging behind the picture.
    total_shift_ms = segment_timings[-1].shift_ms if segment_timings else 0
    max_shift_ms = max((t.shift_ms for t in segment_timings), default=0)
    shifted_count = sum(1 for t in segment_timings if t.shift_ms > 0)
    if shifted_count:
        log(f"  Przesunięte segmenty: {shifted_count}/{len(segment_timings)}, "
            f"maks. opóźnienie: +{max_shift_ms}ms, na końcu: +{total_shift_ms}ms")
    else:
        log("  Brak przesunięć - wszystkie TTS mieszczą się w slotach")

    # Track length = original audio extended by the accumulated shift
    success, total_duration_ms = get_audio_duration_ms(original_audio_path)
    if not success:
        return failed("Błąd: Nie można odczytać długości audio")

    success, message, track_temp_files = create_tts_audio_track(
        segment_timings,
        total_duration_ms + total_shift_ms,
        str(tts_track_path)
    )
    temp_paths.extend(track_temp_files)
    if not success:
        return failed(message)
    log(message)

    # Mix original audio with TTS
    on_step(0.7, "Miksowanie audio...")
    success, message = mix_audio_tracks(
        original_audio_path,
        str(tts_track_path),
        str(mixed_audio_path),
        original_volume=original_volume,
        tts_volume=tts_volume
    )
    if not success:
        return failed(message)
    log(message)

    return DubbingResult(True, message, str(mixed_audio_path), total_shift_ms, temp_paths)
