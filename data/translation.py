#!/usr/bin/env python3
"""
Translation Module
Handles translation of text segments using Google Translator or LLM.

Supports:
- Google Translator (default) - fast, free, requests packed by size
- LLM translation - context-aware, gender-aware grammatical inflection
"""

import re
import time
from typing import List, Tuple, Dict, Optional
from tqdm import tqdm

# Import TRANSLATOR_AVAILABLE flag from validators
from .validators import TRANSLATOR_AVAILABLE

# Conditional import for GoogleTranslator
try:
    from deep_translator import GoogleTranslator
except ImportError:
    pass


# deep-translator sends the text in the GET URL; percent-encoded Polish
# characters take up to 6 bytes each, so packs stay well below the 5000-char cap
GOOGLE_MAX_REQUEST_CHARS = 1500
# Google allows ~5 requests/s before answering HTTP 429
GOOGLE_MIN_REQUEST_INTERVAL_S = 0.25
_last_google_request = 0.0
_LEADING_SPEAKER_MARKER = re.compile(r'\s*(\[SPEAKER_\d+\])\s*')


def _split_speaker_marker(text: str) -> Tuple[str, str]:
    """Split `[SPEAKER_00] text` into (marker, text) - the marker is never sent to Google."""
    match = _LEADING_SPEAKER_MARKER.match(text or "")
    if not match:
        return "", (text or "").strip()
    return match.group(1), text[match.end():].strip()


def _google_request(translator, text: str) -> str:
    """One Google call, spaced out so line-by-line fallbacks do not trip the rate limit."""
    global _last_google_request
    wait = GOOGLE_MIN_REQUEST_INTERVAL_S - (time.monotonic() - _last_google_request)
    if wait > 0:
        time.sleep(wait)
    try:
        return translator.translate(text) or ""
    finally:
        _last_google_request = time.monotonic()


def _translate_one(translator, text: str) -> str:
    try:
        return _google_request(translator, text) or text
    except Exception as e:
        # Keep original text on translation error
        tqdm.write(f"Ostrzeżenie: Nie udało się przetłumaczyć tekstu: {text[:50]}... ({str(e)})")
        return text


def _google_translate_texts(translator, texts: List[str], pbar: tqdm) -> List[str]:
    """
    Translate many short lines with as few Google requests as possible.

    Lines are packed newline-joined up to GOOGLE_MAX_REQUEST_CHARS and split
    back afterwards. A pack that does not come back with the same number of
    lines (Google merged or split one) is redone line by line, so a line can
    never shift onto another segment's timestamps.
    """
    results = list(texts)
    pack: List[int] = []
    pack_chars = 0

    def flush():
        nonlocal pack, pack_chars
        if not pack:
            return
        if len(pack) == 1:
            results[pack[0]] = _translate_one(translator, texts[pack[0]])
        else:
            joined = "\n".join(texts[i] for i in pack)
            try:
                lines = _google_request(translator, joined).split("\n")
            except Exception:
                lines = []
            if len(lines) == len(pack):
                for i, line in zip(pack, lines):
                    results[i] = line.strip() or texts[i]
            else:
                for i in pack:
                    results[i] = _translate_one(translator, texts[i])
        pbar.update(len(pack))
        pack, pack_chars = [], 0

    for idx, text in enumerate(texts):
        if not text:
            pbar.update(1)
            continue
        if "\n" in text or len(text) > GOOGLE_MAX_REQUEST_CHARS:
            # Cannot be newline-packed; send on its own
            flush()
            results[idx] = _translate_one(translator, text)
            pbar.update(1)
            continue
        if pack and pack_chars + len(text) + 1 > GOOGLE_MAX_REQUEST_CHARS:
            flush()
        pack.append(idx)
        pack_chars += len(text) + 1
    flush()

    return results


def _google_translate_segments(
    segments: List[Tuple[int, int, str]],
    source_lang: str,
    target_lang: str
) -> List[Tuple[int, int, str]]:
    translator = GoogleTranslator(source=source_lang, target=target_lang)
    split = [_split_speaker_marker(text) for _, _, text in segments]

    with tqdm(total=len(segments), desc="Translating", unit="seg") as pbar:
        translated = _google_translate_texts(translator, [body for _, body in split], pbar)

    return [
        (start_ms, end_ms, f"{marker} {text}".strip() if marker else text)
        for (start_ms, end_ms, _), (marker, _), text in zip(segments, split, translated)
    ]


def translate_segments(
    segments: List[Tuple[int, int, str]],
    source_lang: str,
    target_lang: str,
    batch_size: int = 50,
    use_llm: bool = False,
    speaker_info: Dict[str, dict] = None,
    llm_provider: str = None,
    llm_model: str = None,
    llm_base_url: str = None,
    llm_api_key: str = None
) -> Tuple[bool, str, List[Tuple[int, int, str]], str]:
    """
    Translate text content of segments while preserving timestamps.

    Supports:
    - Google Translator (default) - fast, segment-by-segment
    - LLM translation (use_llm=True) - context-aware, gender-aware

    Args:
        segments: List of (start_ms, end_ms, text) tuples
        source_lang: Source language code ('pl', 'en', etc.) or 'auto' for auto-detection
        target_lang: Target language code ('pl', 'en', etc.)
        batch_size: Unused, kept for API compatibility (Google requests are packed by size)
        use_llm: Use LLM for translation instead of Google Translator
        speaker_info: Speaker gender info from speaker_analyzer (for LLM)
        llm_provider: LLM provider (openai, ollama, anthropic)
        llm_model: LLM model name
        llm_base_url: LLM API base URL
        llm_api_key: LLM API key

    Returns:
        Tuple of (success: bool, message: str, translated_segments: List, detected_lang: str)
        - detected_lang: The detected source language (or original source_lang if not 'auto')
    """
    if not segments:
        return True, "Brak segmentów do tłumaczenia", [], source_lang

    detected_lang = source_lang

    try:
        # Auto-detect language if source_lang is 'auto'
        if source_lang == 'auto':
            from .srt_reader import detect_language_from_segments
            detected_lang = detect_language_from_segments(segments)
            print(f"Wykryty język źródłowy: {detected_lang}")

            # Check if detected language equals target - skip translation
            if detected_lang == target_lang:
                print(f"Wykryty język ({detected_lang}) jest taki sam jak docelowy ({target_lang}) - pomijam tłumaczenie")
                return True, f"Tłumaczenie pominięte (wykryty język = docelowy: {detected_lang})", segments, detected_lang

            source_lang = detected_lang

        # Try LLM translation if requested
        if use_llm:
            return _translate_with_llm(
                segments, source_lang, target_lang,
                speaker_info, llm_provider, llm_model, llm_base_url, llm_api_key,
                detected_lang
            )

        # Fall back to Google Translator
        if not TRANSLATOR_AVAILABLE:
            return False, "Błąd: deep-translator nie jest zainstalowany. Zainstaluj: pip install deep-translator", [], ""

        print(f"Tłumaczenie {len(segments)} segmentów ({source_lang} -> {target_lang})...")
        translated_segments = _google_translate_segments(segments, source_lang, target_lang)

        return True, f"Przetłumaczono {len(translated_segments)} segmentów", translated_segments, detected_lang

    except Exception as e:
        return False, f"Błąd podczas tłumaczenia: {str(e)}", [], detected_lang


def _translate_with_llm(
    segments: List[Tuple[int, int, str]],
    source_lang: str,
    target_lang: str,
    speaker_info: Dict[str, dict],
    llm_provider: str,
    llm_model: str,
    llm_base_url: str,
    llm_api_key: str,
    detected_lang: str
) -> Tuple[bool, str, List[Tuple[int, int, str]], str]:
    """
    Internal function to handle LLM translation with fallback.
    """
    try:
        from .llm_translator import translate_with_llm, check_llm_availability

        # Check if LLM is available
        available, msg = check_llm_availability(
            llm_provider, llm_model, llm_base_url, llm_api_key
        )

        if not available:
            print(f"LLM niedostępny: {msg}")
            print("Fallback na Google Translator...")
            # Return None to signal fallback should happen
            return _fallback_to_google(
                segments, source_lang, target_lang, detected_lang
            )

        # Attempt LLM translation
        success, message, translated = translate_with_llm(
            segments, source_lang, target_lang,
            speaker_info=speaker_info,
            provider=llm_provider,
            model=llm_model,
            base_url=llm_base_url,
            api_key=llm_api_key
        )

        if success:
            return True, message, translated, detected_lang

        # LLM failed, try fallback
        print(f"LLM translation failed: {message}")
        print("Fallback na Google Translator...")
        return _fallback_to_google(
            segments, source_lang, target_lang, detected_lang
        )

    except ImportError:
        print("Moduł llm_translator niedostępny, używam Google Translator...")
        return _fallback_to_google(
            segments, source_lang, target_lang, detected_lang
        )
    except Exception as e:
        print(f"Błąd LLM: {e}")
        print("Fallback na Google Translator...")
        return _fallback_to_google(
            segments, source_lang, target_lang, detected_lang
        )


def _fallback_to_google(
    segments: List[Tuple[int, int, str]],
    source_lang: str,
    target_lang: str,
    detected_lang: str
) -> Tuple[bool, str, List[Tuple[int, int, str]], str]:
    """
    Fallback translation using Google Translator.
    """
    if not TRANSLATOR_AVAILABLE:
        return False, "Błąd: deep-translator nie jest zainstalowany i LLM niedostępny", [], detected_lang

    try:
        print(f"Tłumaczenie {len(segments)} segmentów ({source_lang} -> {target_lang})...")
        translated_segments = _google_translate_segments(segments, source_lang, target_lang)

        return True, f"Przetłumaczono {len(translated_segments)} segmentów (Google)", translated_segments, detected_lang

    except Exception as e:
        return False, f"Błąd podczas tłumaczenia: {str(e)}", [], detected_lang
