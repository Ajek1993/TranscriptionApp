#!/usr/bin/env python3
"""
Segment processing utilities for transcription segments.

This module provides functions for:
- Splitting long segments into smaller chunks
- Filling gaps in timestamps
- Formatting timestamps for SRT output
"""

import re
from typing import List, Tuple


def collapse_repeated_phrases(text: str, max_ngram: int = 8, min_repeats: int = 3) -> Tuple[str, int]:
    """
    Collapse a word n-gram repeated `min_repeats`+ times in a row down to one occurrence.

    Whisper/WhisperX occasionally get stuck decoding the same short phrase over
    and over ("w porządku, w porządku, w porządku, ...") when the underlying
    audio is ambiguous - silence, background noise/music, distant or unclear
    speech. It's a known decoding degeneracy (nothing in the default decode
    settings penalizes repetition), not the model inventing new content.
    Two or three natural repeats ("nie, nie", "chodź, chodź") happen in real
    speech, so only runs of `min_repeats` or more are touched.

    Args:
        text: Segment text to clean
        max_ngram: Longest repeated phrase (in words) to look for
        min_repeats: Minimum consecutive repeats before collapsing

    Returns:
        Tuple of (cleaned_text, number_of_collapsed_runs)
    """
    words = text.split(' ')
    n_words = len(words)
    result = []
    collapsed_runs = 0
    i = 0

    while i < n_words:
        collapsed_here = False
        # Shortest n-gram first: that's the true repetition period. Trying
        # longer ones first can match a multiple of the real period (e.g. a
        # 6-word block in a run of "w porządku,") and only partially collapse
        # the run instead of consuming all of it.
        largest_n = min(max_ngram, (n_words - i) // min_repeats)
        for n in range(1, largest_n + 1):
            phrase = words[i:i + n]
            repeats = 1
            j = i + n
            while j + n <= n_words and words[j:j + n] == phrase:
                repeats += 1
                j += n
            if repeats >= min_repeats:
                result.extend(phrase)
                i = j
                collapsed_runs += 1
                collapsed_here = True
                break
        if not collapsed_here:
            result.append(words[i])
            i += 1

    return ' '.join(result), collapsed_runs


_HALLUCINATION_PATTERNS = [re.compile(p, re.IGNORECASE) for p in [
    r'^редактор(ы)?\s+субтитров\b',
    r'^корректор\b',
    r'^субтитры\s+(сделал|сделала|составил|составила|подготовил|подготовила|переводил|переводила|создавал[аи]?)\b',
    r'^(edytor|redaktor)\s+napis[oó]w\b',
    r'^t[łl]umaczenie\s+i\s+napisy\b',
    r'^napisy\s+(stworzone|wykonane|przygotowane)\s+przez\b',
    r'^subtitles?\s+(by|created\s+by|made\s+by)\b',
    r'^www\.amara\.org\b',
]]


def strip_known_hallucinations(text: str) -> Tuple[str, bool]:
    """
    Detect segments matching known Whisper hallucination templates.

    Whisper was trained on huge amounts of subtitled video whose captions
    open/close with an editor credit line ("Редактор субтитров ...",
    "napisy stworzone przez ...", "subtitles by ..."). On silent or
    ambiguous audio (intro silence, background music, quiet speech) it
    reproduces that credit line instead of real content, with the name
    varying but the surrounding template fixed - hence structural regexes
    rather than a literal phrase list.

    Returns:
        Tuple of (text, is_hallucination). When is_hallucination is True,
        the segment should be dropped entirely rather than kept.
    """
    stripped = text.strip()
    for pattern in _HALLUCINATION_PATTERNS:
        if pattern.match(stripped):
            return '', True
    return text, False


def split_long_segments(
    segments: List[Tuple[int, int, str]],
    max_duration_ms: int = 10000,
    max_words: int = 15
) -> List[Tuple[int, int, str]]:
    """
    Split long segments into smaller ones based on duration and word count.

    Args:
        segments: List of (start_ms, end_ms, text) tuples
        max_duration_ms: Maximum segment duration in milliseconds
        max_words: Maximum words per segment

    Returns:
        List of split segments
    """
    max_duration_ms = max(1, max_duration_ms)
    max_words = max(1, max_words)
    result = []

    for start_ms, end_ms, text in segments:
        # If segment is short enough, keep as is
        if end_ms - start_ms <= max_duration_ms and len(text.split()) <= max_words:
            result.append((start_ms, end_ms, text))
            continue

        # Sentence boundaries first; time is shared out by character count
        pieces = [p.strip() for p in re.split(r'(?<=[.!?])\s+', text) if p.strip()]
        time_per_char = (end_ms - start_ms) / max(1, sum(len(p) for p in pieces))
        current_time = start_ms

        for index, piece in enumerate(pieces):
            piece_end = end_ms if index == len(pieces) - 1 else min(
                end_ms, current_time + int(len(piece) * time_per_char))
            result.extend(_split_by_words(current_time, piece_end, piece, max_duration_ms, max_words))
            current_time = piece_end

    return result


def _split_by_words(start_ms: int, end_ms: int, text: str,
                    max_duration_ms: int, max_words: int) -> List[Tuple[int, int, str]]:
    """
    Split one sentence into equal word chunks until each fits both limits.

    The chunk count honours the duration limit too - before, a single long
    sentence was only ever split by word count, so the duration setting had
    no effect on it.
    """
    words = text.split()
    duration_ms = end_ms - start_ms
    chunks = max(-(-len(words) // max_words), -(-duration_ms // max_duration_ms))
    chunks = max(1, min(chunks, len(words)))
    if chunks == 1:
        return [(start_ms, end_ms, text)]

    words_per_chunk = -(-len(words) // chunks)
    time_per_word = duration_ms / len(words)
    result = []
    current_time = start_ms
    for i in range(0, len(words), words_per_chunk):
        chunk = words[i:i + words_per_chunk]
        chunk_end = end_ms if i + words_per_chunk >= len(words) else min(
            end_ms, current_time + int(len(chunk) * time_per_word))
        result.append((current_time, chunk_end, ' '.join(chunk)))
        current_time = chunk_end
    return result


def fill_timestamp_gaps(
    segments: List[Tuple[int, int, str]],
    max_gap_to_fill_ms: int = 2000,
    min_pause_ms: int = 200
) -> List[Tuple[int, int, str]]:
    """
    Fill only small gaps in timestamps by extending segments.
    Large gaps (silence/music) are preserved.

    Args:
        segments: List of (start_ms, end_ms, text) tuples
        max_gap_to_fill_ms: Maximum gap size to fill (larger gaps preserved)
        min_pause_ms: Minimum pause to leave between segments

    Returns:
        List of segments with small gaps filled
    """
    if not segments:
        return segments

    result = []

    for i, (start_ms, end_ms, text) in enumerate(segments):
        if i < len(segments) - 1:
            next_start_ms = segments[i + 1][0]
            gap_ms = next_start_ms - end_ms

            # Only fill small gaps; never shrink a segment - a gap shorter
            # than min_pause_ms would otherwise pull the end before its original
            if 0 < gap_ms <= max_gap_to_fill_ms:
                new_end_ms = max(end_ms, next_start_ms - min_pause_ms)
                result.append((start_ms, new_end_ms, text))
            else:
                # Large gap - preserve it
                result.append((start_ms, end_ms, text))
        else:
            result.append((start_ms, end_ms, text))

    return result


def merge_segments_for_narrator(
    segments: List[Tuple[int, int, str]],
    max_gap_to_merge_ms: int = 300,  # Zmniejszone z 500 - mniej agresywne łączenie
    max_merged_duration_ms: int = 30000  # Max 30s merged segment
) -> List[Tuple[int, int, str]]:
    """
    Łączy sąsiednie segmenty dla trybu lektora.
    Zmniejsza liczbę osobnych plików TTS i eliminuje kumulację pauz.

    Args:
        segments: List of (start_ms, end_ms, text) tuples
        max_gap_to_merge_ms: Maksymalna przerwa do połączenia (ms)
        max_merged_duration_ms: Maksymalny czas połączonych segmentów (ms)

    Returns:
        List of merged segments
    """
    if not segments:
        return []

    result = []
    current_start, current_end, current_text = segments[0]

    for next_start, next_end, next_text in segments[1:]:
        gap_ms = next_start - current_end
        merged_duration = next_end - current_start

        # Łącz jeśli: mała przerwa I nie przekraczamy max czasu
        if gap_ms <= max_gap_to_merge_ms and merged_duration <= max_merged_duration_ms:
            current_end = next_end
            current_text = current_text + " " + next_text
        else:
            result.append((current_start, current_end, current_text))
            current_start, current_end, current_text = next_start, next_end, next_text

    result.append((current_start, current_end, current_text))
    return result


def format_srt_timestamp(ms: int) -> str:
    """
    Convert milliseconds to SRT timestamp format (HH:MM:SS,mmm).

    Args:
        ms: Time in milliseconds

    Returns:
        Formatted timestamp string in SRT format
    """
    total_seconds = ms // 1000
    milliseconds = ms % 1000

    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60

    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"
