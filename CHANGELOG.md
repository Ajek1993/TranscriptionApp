# Changelog

Wszystkie ważne zmiany w projekcie będą dokumentowane w tym pliku.

## [Nieopublikowane]

### Dodano
- **Automatyczna aktualizacja yt-dlp** (`data/ytdlp_updater.py`) - YouTube regularnie psuje starsze wersje, a venv/obraz Dockera sam się nie aktualizuje
  - Przed pobieraniem z YouTube raz na dobę sprawdzana jest najnowsza wersja na PyPI i w razie potrzeby wykonywane `pip install -U "yt-dlp[default]"`
  - Po nieudanym pobraniu (poza filmami prywatnymi/niedostępnymi) aktualizacja jest sprawdzana od razu, a pobieranie ponawiane z nową wersją
  - Brak sieci lub błąd pip daje tylko ostrzeżenie; wyłączenie przez `YTDLP_AUTO_UPDATE=0`
- **Dependabot** (`.github/dependabot.yml`) - cotygodniowy PR podbijający minimalną wersję yt-dlp w plikach requirements

### Naprawiono
- **`UnicodeDecodeError` w konsoli przy plikach z polskimi znakami w nazwie** (np. „PRZETESTOWAŁEM ...")
  - Wyjście ffmpeg/ffprobe/yt-dlp było dekodowane stroną kodową Windows (cp1250), w której bajt `0x81` z „Ł" w UTF-8 nie istnieje; wątek czytający padał, a komunikaty błędów ffmpeg przepadały
  - Wszystkie wywołania idą teraz przez `run_cmd()` z jawnym UTF-8
- **Lektor rozjeżdżający się z obrazem i ucinane końcówki dubbingu** - Edge TTS dokleja do każdego pliku ~0,15 s ciszy na początku i 0,5-1,5 s na końcu (plik nigdy nie jest krótszy niż ~1,87 s)
  - Cisza była liczona jak mowa, więc prawie każda krótka kwestia „nie mieściła się", przyspieszanie nic nie dawało, a opóźnienie narastało; na 100-sekundowej scenie testowej doszło do +19,6 s i 9 ostatnich kwestii w ogóle nie było słychać
  - Cisza jest teraz przycinana po każdej generacji (`trim_tts_silence()`), a dopasowanie w slot liczy samą mowę: na tej samej scenie maks. opóźnienie +0,5 s, żadna kwestia nie wypada
  - Miks nie kończy się już razem z oryginałem, więc w trybie samego audio dubbing dłuższy niż oryginał nie jest ucinany
- **Edge TTS zwracający HTTP 403** - starsze wersje biblioteki są odrzucane przez serwer; wymagane `edge-tts>=7.3.1`
- **Dubbing w CLI kończący się `ValueError: too many values to unpack`** - CLI rozpakowywało 2 z 3 wartości zwracanych przez łączenie ścieżki TTS
- **Napisy dwujęzyczne w GUI pokazujące dwa razy ten sam tekst** - zamiast oryginału trafiało tam tłumaczenie; przy wgranym SRT (bez oryginału) wypalane są napisy jednojęzyczne z ostrzeżeniem
- **Tryb „Tylko audio WAV" w GUI** - gotowy plik był usuwany przy sprzątaniu, zanim Gradio zdążyło go udostępnić
- **Zamienione pola w opisie pobranego wideo/audio** („av1x1920, codec: 1080") - ffprobe zwraca pola we własnej kolejności; odczyt po nazwie (JSON)
- **CLI pomijające diaryzację mimo `HF_TOKEN` w `.env`** - token jest teraz domyślną wartością `--hf-token`
- **Opcje segmentacji dubbingu**
  - W CLI tryb lektora i dzielenie kwestii zmieniały też plik SRT i wypalane napisy; teraz działają tylko na dubbing i działają także z `--subtitle-file`
  - Pola „Maks. długość segmentu", „Maks. słów", „Wypełnij luki", „Min. pauza", „Maks. luka" w GUI nie miały żadnego efektu - są podpięte
  - Limit długości segmentu nie dzielił kwestii złożonych z jednego zdania; wypełnianie luk mogło skracać segment, gdy przerwa była krótsza niż minimalna pauza

### Zmieniono
- **Wydajność dubbingu** - Edge TTS generuje 4 segmenty równolegle, a ścieżka TTS jest składana w pamięci zamiast ok. 2 procesów ffmpeg na segment (40 segmentów: 6,0 s → 0,14 s); miks audio w jednym przebiegu ffmpeg zamiast trzech
- **Wypalanie napisów na GPU** (`h264_nvenc`, CQ 29 dobrane do jakości x264 CRF 23) z automatycznym powrotem do libx264; audio AAC jest kopiowane zamiast kodowania od nowa (40 s 1080p: 36 s → 13 s)
- **Mniejsze zużycie VRAM w WhisperX** - modele transkrypcji, alignmentu i diaryzacji są zwalniane po każdym etapie (z diaryzacją: szczyt 3869 → 3037 MiB)
- **Tłumaczenie Google paczkami** - kilka kwestii w jednym zapytaniu (z bezpiecznym powrotem do pojedynczych, gdy liczba linii się nie zgadza) i odstęp między zapytaniami, żeby nie trafiać na limit Google
- **Wspólny etap dubbingu dla CLI i GUI** (`data/dubbing_pipeline.py`) - TTS, rozmieszczenie, łączenie ścieżki i miks w jednym miejscu
- **Wynik transkrypcji** - `transcribe_chunk()` zwraca zawsze `TranscriptionResult` niezależnie od opcji

### Usunięto
- Opcja timeoutu transkrypcji (`--transcription-timeout`, pole w GUI) - nigdy nie działała, a wątku na GPU nie da się bezpiecznie przerwać
- Martwy kod po faster-whisper i nieużywane importy w `transcribe.py`
- **Halucynowana stopka redakcyjna na początku napisów** (np. "Редактор субтитров Н. Новиков" / "Edytor napisów N. Nowikow") - znany artefakt Whispera: model trenowany na materiałach z taką stopką w napisach potrafi ją "wymyślić" zamiast realnej treści, gdy audio jest ciche lub niejednoznaczne (cisza/muzyka na starcie nagrania)
  - Standardowe progi anty-halucynacyjne faster-whisper (`no_speech_threshold` itp.) nie mają efektu w trybie batched, którego używa WhisperX - jedynym skutecznym podejściem jest filtrowanie tekstu
  - Nowa funkcja `strip_known_hallucinations()` w `data/segment_processor.py` rozpoznaje strukturalny wzorzec tej stopki (redaktor/korektor napisów + dowolne nazwisko) po rosyjsku, polsku i angielsku i usuwa cały segment, zamiast dopuszczać go do tłumaczenia i zapisu
  - Filtr działa na oryginalnym tekście z Whispera, przed tłumaczeniem, w obu silnikach (Whisper i WhisperX); liczba usuniętych segmentów jest zgłaszana w statusie transkrypcji
- **Pobieranie z YouTube kończące się błędem 403** - w yt-dlp 2026.08.19 wymuszony klient `android_vr` wymaga PO Tokena, przez co pobieranie audio/wideo nie działało
  - Usunięto nadpisywanie `player_client` - yt-dlp sam dobiera klientów, aktualizowanych razem z jego wydaniami
  - Włączono runtime JS (deno, a jako fallback node) do rozwiązywania wyzwań playera YouTube; zależność zmieniona na `yt-dlp[default]>=2026.08.19` (zawiera `yt-dlp-ejs`), obraz Docker zawiera deno
  - yt-dlp jest uruchamiany przez `python -m yt_dlp` zamiast `yt-dlp.exe`, którego launcher przestaje działać po przeniesieniu venv
  - Poprawiono przekazywanie opcji do API yt-dlp w `get_video_title` / `get_youtube_audio_languages` (lista klientów była podawana jako jeden string)
- **Pobieranie z YouTube zawieszające się na 10% dla linków z playlistą** (np. `watch?v=X&list=RD...` z YouTube Mix)
  - Odczyt tytułu filmu przechodził całą playlistę film po filmie i mógł bez końca czekać na zerwane połączenie
  - Wszystkie wywołania yt-dlp (CLI i API) pobierają teraz tylko wskazany film (`--no-playlist`) i przerywają zablokowane połączenia po 30 s (`--socket-timeout`)
- **Transkrypcja WhisperX w GUI kończąca się błędem "DLL load failed" (onnxruntime) na Windows**
  - `pandas<2.0` (wymagane przez Coqui TTS) dołącza stary `msvcp140.dll`; gdy gradio załaduje pandas przed WhisperX, onnxruntime nie może się zainicjalizować
  - `gui.py` ładuje teraz onnxruntime przed gradio, dzięki czemu wczytuje się właściwa biblioteka uruchomieniowa

## [5.3.0] - 2026-08-09

### Naprawiono
- **Zapętlone powtórzenia w transkrypcji** ("w porządku, w porządku, w porządku, ..." powielone kilkanaście razy) - znany artefakt dekodowania Whisper/WhisperX, gdy audio w danym fragmencie jest niejednoznaczne (cisza, szum, muzyka, niewyraźna mowa); model utyka w pętli tej samej frazy
  - WhisperX otrzymuje teraz `repetition_penalty` i `no_repeat_ngram_size` przy dekodowaniu, żeby ograniczyć powstawanie takich pętli u źródła
  - Dodatkowo tekst każdego segmentu (oba silniki) przechodzi przez `collapse_repeated_phrases()`, która zwija ciąg 3+ identycznych powtórzeń frazy do jednego wystąpienia
  - Skrócone fragmenty są zgłaszane w statusie transkrypcji, żeby dało się je zweryfikować ręcznie
- **Transkrypcja z niewłaściwej ścieżki audio** - główna przyczyna napisów „przetłumaczonych z rosyjskiego" i rozjechanych czasów
  - Ekstrakcja audio nie podawała ffmpeg opcji `-map`, więc ffmpeg sam wybierał ścieżkę: najpierw oznaczoną flagą `default`, a w razie jej braku tę o największej liczbie kanałów
  - W ripach filmowych obie te reguły wskazują na dubbing/lektora (zwykle 5.1) zamiast na oryginał 2.0
  - Whisper transkrybował więc obcojęzyczny dubbing, a napisy dziedziczyły jego przesunięcia czasowe
  - Ścieżka jest teraz wybierana jawnie: zgodna z językiem źródłowym, a domyślnie pierwsza w pliku
- **Diaryzacja gubiona przy tłumaczeniu LLM** - znaczniki `[SPEAKER_XX]` były usuwane z przetłumaczonego tekstu, przez co wynik diaryzacji przepadał; teraz są odtwarzane na podstawie oryginału
- **Ciche pomijanie diaryzacji i alignmentu** - brak `HF_TOKEN` lub błąd alignmentu kończył się tylko wpisem w konsoli; ostrzeżenia trafiają teraz do statusu w GUI
- **Zduplikowany `build_ytdlp_video_download_cmd`** w `transcribe.py` przesłaniał wersję z `command_builders.py`, więc CLI pobierało wideo starą komendą
- **Znaczniki mówców czytane przez TTS** - `[SPEAKER_00]` jest usuwane przed syntezą mowy

### Dodano
- **Wybór ścieżki audio** dla plików wielościeżkowych
  - GUI: lista ścieżek (język, kanały, kodek, tytuł) pojawia się automatycznie po wczytaniu pliku z wieloma ścieżkami
  - CLI: `--audio-track N` oraz `--list-audio-tracks PATH`
  - Wybrana ścieżka i pełna lista dostępnych są raportowane w statusie
- Wymuszanie oryginalnej ścieżki audio przy pobieraniu z YouTube (obrona przed automatycznym dubbingiem AI)

### Zmieniono
- **Word-level alignment WhisperX domyślnie włączony** - bez niego timestampy pochodzą z bloków VAD i potrafią się rozjechać o sekundy (CLI: `--no-whisperx-align` przywraca poprzednie zachowanie)
- Domyślny model GLM zaktualizowany do `glm-5.2`
- Minimalna wersja yt-dlp podniesiona do 2026.07.04

## [5.2.0] - 2026-02-08

### Dodano
- **Korekta SRT przez LLM**: Nowy moduł `data/srt_corrector.py` do naprawy literówek i błędów OCR
  - Automatyczne filtrowanie credits/metadanych z napisów
  - Usuwanie nazwisk aktorów (all-caps) z początku/końca segmentów
  - Wykrywanie napisów końcowych (end credits) z rolami filmowymi
  - Usuwanie łączników credits ("and", "&")
  - Korekta błędów OCR przez LLM (wielkie litery w środku słów)
- **Nowa zakładka "Korekta SRT"** w GUI do standalone korekty plików SRT
- **Opcja korekty SRT przed dubbingiem** - checkbox w zakładce Dubbing (widoczny przy użyciu własnego SRT)

## [5.1.1] - 2026-02-07

### Naprawiono
- Błąd z plikami wyjściowymi w Gradio (FileNotFoundError) - zamiana ścieżek względnych na absolutne

### Zmieniono
- Integracja tłumaczenia LLM z zakładką Dubbing (auto-transkrypcja używa teraz opcji LLM)
- HuggingFace Token przeniesiony z GUI do pliku .env (HF_TOKEN)
- Domyślny provider LLM zmieniony na Anthropic
- Usuwanie markerów mówców ([SPEAKER_XX]) z tłumaczeń LLM
- Panel informacyjny o opcjach transkrypcji w zakładce Dubbing

### Dodano
- Opcja LLM_DEBUG w .env do logowania promptów LLM
- Logowanie diagnostyczne w tworzeniu wideo z dubbingiem

## [5.1.0] - 2026-02-07

### Dodano
- **Tłumaczenie LLM**: Nowy tryb tłumaczenia przez modele językowe (OpenAI, Anthropic, Ollama)
  - Kontekstowe tłumaczenie całej transkrypcji zamiast segment po segmencie
  - Wykrywanie płci mówców na podstawie analizy pitch głosu (librosa)
  - Poprawna odmiana gramatyczna dla każdego mówcy (on/ona)
  - Przetwarzanie w batchach dla długich transkrypcji
  - Automatyczny fallback na Google Translator przy błędzie LLM
- **Nowe moduły**:
  - `data/llm_translator.py` - Tłumaczenie przez LLM z obsługą wielu providerów
  - `data/speaker_analyzer.py` - Analiza płci mówców na podstawie pitch głosu
- **Nowe argumenty CLI**:
  - `--llm-translate` - Użyj LLM zamiast Google Translator
  - `--llm-provider` - Provider LLM (openai, ollama, anthropic)
  - `--llm-model` - Model LLM
  - `--llm-base-url` - Custom base URL API
  - `--llm-api-key` - Klucz API LLM
  - `--detect-gender` - Wykryj płeć mówców dla odmiany gramatycznej
- **Obsługa .env**: Automatyczne ładowanie zmiennych środowiskowych z pliku `.env` (python-dotenv)
- **GUI**: Nowa sekcja "Tłumaczenie LLM (kontekstowe)" w zakładce Transkrypcja

### Zmieniono
- Rozszerzono `data/translation.py` o obsługę LLM z fallback na Google
- Rozszerzono `data/transcription_engines.py` o wykrywanie płci mówców
- Zaktualizowano `requirements.txt` i `requirements-windows.txt` o nowe zależności

## [5.0.3] - 2026-02-02

### Zmieniono
- Domyślny silnik transkrypcji zmieniony z OpenAI Whisper na WhisperX (CLI i GUI)

## [5.0.2] - 2026-02-01

### Naprawiono
- Dodano automatyczne czyszczenie plików tymczasowych Gradio (AppData/Local/Temp/gradio) po zakończeniu transkrypcji, dubbingu oraz przy zamykaniu aplikacji

## [5.0.1] - 2026-02-01

### Zmieniono
- Zaktualizowano komendy yt-dlp dla kompatybilności z YouTube 2026 (nowe player_client: android_vr, web_safari)
- Rozszerzono formaty pobierania audio/wideo o dodatkowe warianty (webm fallback)
- Podniesiono minimalną wersję yt-dlp do >=2026.01.31

## [5.0.0] - 2025-01-25

### Dodano
- **Nowy interfejs GUI (Gradio)** z trzema zakładkami:
  - **Transkrypcja**: Pełna obsługa transkrypcji z YouTube i plików lokalnych
  - **Dubbing/Napisy**: Generowanie dubbingu TTS i wgrywanie napisów
  - **Pobieranie**: Pobieranie wideo i audio z YouTube

- **Nowe moduły**:
  - `gui.py` - Główny plik GUI oparty na Gradio
  - `data/gui/config.py` - Konfiguracja (modele, języki, głosy TTS)
  - `data/gui/handlers.py` - Handlery zdarzeń dla wszystkich zakładek
  - `data/validators.py` - Walidacja URL YouTube, plików wideo, plików SRT

- **Walidacja w czasie rzeczywistym**:
  - Sprawdzanie poprawności URL YouTube podczas wpisywania
  - Walidacja rozszerzeń plików lokalnych
  - Weryfikacja plików SRT

- **Dynamiczne formularze**:
  - Pokazywanie/ukrywanie pól w zależności od wyboru
  - Aktualizacja dropdownów (np. głosy TTS zależne od silnika)

### Zmieniono
- Rozszerzono `command_builders.py` o nowe funkcje dla GUI
- Zaktualizowano `tts_generator.py` dla lepszej integracji z GUI
- Zaktualizowano `validators.py` o nowe funkcje walidacji

### Naprawiono
- Poprawki w obsłudze plików tymczasowych w GUI
- Lepsze zarządzanie pamięcią CUDA w handlerach GUI

---

## [4.4.0] - 2025-01-23

### Dodano
- **Tryb lektora (narrator mode)**: Nowy tryb optymalizujący synchronizację dubbingu TTS
  - Flaga `--narrator-mode` aktywuje tryb lektora
  - Parametr `--merge-gap` kontroluje łączenie segmentów (50-300 ms)
- **Zarządzanie pamięcią GPU**: Funkcja `clear_cuda_cache()` do czyszczenia pamięci CUDA
- **Sprawdzanie VRAM**: Funkcja `check_vram_for_model()` weryfikuje dostępność pamięci
- **Predykcja overflowu**: Ostrzeżenia przed przepełnieniem VRAM

### Usunięto
- **faster-whisper**: Zastąpienie problematycznego faster-whisper przez OpenAI Whisper

### Zmieniono
- Rozszerzenie tłumacza o dodatkowe języki
- Poprawki dla modelu Coqui XTTS v2
- Nowy parametr `--speed` dla kontroli prędkości
- Nowy moduł `srt_reader.py` do wczytywania plików SRT

---

## [4.3.0] - 2025-01-15

### Dodano
- **Napisy dwujęzyczne (ASS)**: Flagi `--dual-language` do wgrywania napisów z oryginałem i tłumaczeniem
- **Format ASS**: Wsparcie dla plików ASS obok SRT
- **Nowe moduły**:
  - `ass_writer.py` - Generowanie dwujęzycznych napisów ASS
  - `warning_suppressor.py` - Tłumienie ostrzeżeń bibliotek trzecich

### Zmieniono
- Rozszerzenie architektury: 13 → 15 wyspecjalizowanych modułów
- Ulepszone `command_builders.py`: Automatyczne wykrywanie formatu napisów
- Ulepszone `audio_mixer.py`: Uniwersalna obsługa SRT i ASS

---

## [4.2.0] - 2025-01-10

### Dodano
- **Refaktoryzacja architektury**: Podział monolitu na 13 wyspecjalizowanych modułów
- **Moduły**: output_manager, command_builders, validators, youtube_processor, audio_processor,
  device_manager, transcription_engines, segment_processor, translation, srt_writer,
  tts_generator, audio_mixer, utils

---

## [4.1.0] - 2025-01-05

### Dodano
- **Coqui TTS**: Lokalny silnik TTS z modelami 100-500MB
- **Argumenty CLI**: `--tts-engine`, `--coqui-model`, `--coqui-speaker`
- **Rozszerzone języki Edge TTS**: Niemiecki, Francuski, Hiszpański, Włoski, Rosyjski,
  Japoński, Chiński, Koreański, Ukraiński, Czeski

---

## [4.0.0] - 2024-12-20

### Dodano
- **WhisperX**: Zaawansowany silnik z word-level alignment i speaker diarization
- **Refaktoryzacja**: `transcribe_chunk()` jako dispatcher do silników

### Zmieniono
- **Dockerfile**: Zmiana z devel (8-10GB) na runtime (3-4GB)
- **CUDA**: Aktualizacja do 12.4 + cuDNN 9 Runtime

---

## [3.2.0] - 2024-12-10

### Dodano
- **Pełna dockeryzacja**: CUDA 12.8 + cuDNN 9
- **GPU/CPU fallback**: Automatyczne wykrywanie w Docker
- **docker-compose**: Łatwe uruchamianie

---

## [3.1.0] - 2024-12-05

### Dodano
- **Wgrywanie napisów**: Flaga `--burn-subtitles`
- **Customizacja stylu**: Parametr `--subtitle-style`

---

## [3.0.0] - 2024-11-20

### Dodano
- **Dubbing TTS**: Microsoft Edge TTS
- **Pobieranie wideo**: Flaga `--download`
- **Wybór silnika**: Parametr `--engine`

---

## [2.0.0] - 2024-11-10

### Dodano
- **Pliki lokalne**: Flaga `--local`
- **Tłumaczenie**: Flaga `--translate`

---

## [1.0.0] - 2024-11-01

### Dodano
- Pierwsza wersja
- Podstawowa transkrypcja z YouTube
- Generowanie plików SRT
