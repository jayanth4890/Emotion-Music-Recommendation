# 🎵 Emotion-Music AI

A real-time facial emotion recognition and context-aware multilingual music recommendation app built with **Streamlit**, **streamlit-webrtc**, **DeepFace**, **Google Gemini**, and **YouTube Data API v3**.

---

## 🏗️ Architecture

```text
Browser Webcam (WebRTC)  ──or──  Local OpenCV Camera (macOS/dev)
   │
   ▼
app.py (EmotionVideoProcessor / OpenCV capture loop)
   │  - Non-blocking video frame rendering with overlay badge
   │  - Throttled ~1 Hz frame sampling
   ▼
emotion_detector.py (Host IPC Client)
   │  - Persistent stdin/stdout JSON IPC with timeout guards
   │  - Exponential-backoff crash recovery (0.25s → 2.0s) + atomic fallback
   │  - Forwards DEEPFACE_DETECTOR_BACKEND (auto-maps opencv → yunet on OpenCV 5.0+)
   ▼
emotion_worker.py (Isolated DeepFace / TensorFlow Subprocess)
   │  - Redirects library stdout → stderr; pristine JSON over raw IPC stdout
   ▼
mood_state_machine.py (Two-Phase Mood Stability State Machine)
   │  - Phase 1: 25s initial baseline (min confidence 30%, confidence-weighted vote)
   │  - Phase 2: Updates ONLY after a different emotion sustains ≥ 20s continuously
   ▼
Background Recommendation Worker (app.py)
   │  - Non-blocking thread inside camera loops with live elapsed timer
   │  - 25s watchdog fallback so slow API calls never leave the playlist blank
   │  - Immediate manual refresh via "Apply Filters" button
   ▼
ai_recommender.py (Google Gemini Engine)
   │  - 15s HTTP timeout via google-genai HttpOptions
   │  - Model fallback: gemini-3.6-flash → gemini-3.1-flash-lite → gemini-2.5-pro
   │  - Injects emotion, confidence, language, genre, artist, time of day,
   │    liked song hints, and disliked/excluded titles
   │  - JSON Schema enforcement + cross-regional & English language validation guard
   ▼
youtube_service.py / music_player.py (YouTube Verification Pipeline)
   │  - YouTube Data API v3 search (Music category) + oEmbed embeddability check
   │  - Similarity & official-channel scoring (≥ 0.50), banned-pattern filter
   │    (covers, reactions, karaoke, parodies, loops, shorts)
   │  - Title cleanup for brackets, promos, unclosed parens/quotes, and artist splits
   │  - 79-track curated fallback catalog across 6 languages & all 7 emotions
   ▼
Embedded YouTube Player (st.video) + Collection & Feedback Panel
   │  - Save / Like / Dislike actions persisted in session state
   │  - Tabbed collection table (Saved / Liked / Disliked) with metadata & links
   │  - Likes guide future Gemini prompts; dislikes are excluded from results
```

---

## ✨ Key Features

- **Dual Camera Modes:**
  - **Browser Camera (WebRTC)** (default) via `streamlit-webrtc` + `aiortc` for cloud and remote browsers.
  - **Local OpenCV Camera** for direct local hardware capture.
- **Deadlock-Free Emotion Detection:** Runs DeepFace/TensorFlow in an isolated subprocess with automatic backend selection (`yunet` on OpenCV 5.0+, `opencv` Haar cascades on OpenCV ≤ 4.x), exponential-backoff self-healing recovery, and atomic subprocess fallback.
- **Two-Phase Mood Stability:**
  - **Initial Baseline (25s):** Filters detections below 30% confidence and selects the dominant emotion using confidence-weighted voting (observation count as tie-breaker).
  - **Continuous Monitoring (20s threshold):** Ignores transient flickers and regenerates 5 songs only when a different mood sustains continuously for at least 20 seconds.
- **Non-Blocking Recommendations & Filters:**
  - Fetches recommendations on a background thread during live camera streaming (no frame freeze), showing live elapsed time and falling back to curated tracks automatically if a live request exceeds 25s.
  - Filter by **Target Language** (`Multilingual`, `Telugu`, `Hindi`, `Tamil`, `Malayalam`, `Kannada`, `English`), **Target Artist**, and **Preferred Genre**, and apply immediately with **Apply Filters** once a mood is locked.
- **Verified YouTube Playback & Fallback Catalog:**
  - Returns 5 deduplicated, embeddable YouTube tracks per update via official YouTube Data API v3 + oEmbed verification.
  - Falls back to a **79-track curated catalog** covering all 6 languages (`English`: 22, `Telugu`: 14, `Hindi`: 13, `Tamil`: 12, `Malayalam`: 10, `Kannada`: 8) and all 7 emotions (`Happy`: 26, `Neutral`: 19, `Sad`: 18, `Angry`: 16, `Surprise`: 11, `Fear`: 10, `Disgust`: 10).
- **Your Collection & Feedback Panel:** Tracks **Saved**, **Liked**, and **Disliked** songs with title, artist, language, locked mood, genre, timestamp, and clickable YouTube links.
- **Diagnostics & Pipeline Health:** Collapsible panel reporting camera mode, WebRTC/sampled frame counts, worker PID (`Not started` when idle), crashes/recoveries, inference latency, queue size, and mood state machine status.

---

## 📁 Repository Structure

```text
Emotion-Music-Recommendation/
├── app.py                           # Streamlit UI, WebRTC/OpenCV loops, async recommendations & collection panel
├── mood_state_machine.py            # Two-phase mood state machine (25s confidence-weighted baseline, 20s change)
├── emotion_detector.py              # Host-side subprocess IPC client with exponential-backoff recovery
├── emotion_worker.py                # Isolated DeepFace inference worker (YuNet / Haar backend selection)
├── ai_recommender.py                # Gemini engine (15s timeout, schema, language guard, feedback prompts)
├── youtube_service.py               # YouTube Data API v3 search, title cleaner, oEmbed check & 79-track catalog
├── music_player.py                  # Track resolution facade over YouTubeService
├── utils.py                         # Logging and assets directory helpers
├── assets/
│   ├── weights/                     # Local YuNet ONNX model weights
│   ├── haarcascades/                # Haar cascade XMLs for OpenCV <= 4.x compatibility
│   ├── benchmark_report.json        # Latest worker IPC benchmark output
│   └── youtube_pipeline_report.json # Latest YouTube pipeline test output
├── requirements.txt                 # Python dependencies
├── .env.example                     # Sanitized environment variable template
├── .gitignore                       # Git exclusions (.env, .env.example, .venv, cache, temp frame)
├── .python-version                  # Target Python version
├── test_cloud_deployment.py         # WebRTC, STUN/TURN, 1 Hz throttling & secrets sync tests (7 tests)
├── test_mood_state_machine.py       # MoodStateMachine unit tests (18 tests)
├── test_mood_integration.py         # Two-phase mood lifecycle integration test
├── test_recommendation_quality.py   # Deduplication, language, diversity & source transparency tests (10 tests)
├── test_worker_ipc.py               # DeepFace worker IPC benchmark & crash recovery test
├── test_youtube_pipeline.py         # YouTube search, negative filter, cache & recommender pipeline tests (8 tests)
└── test_e2e_pipeline.py             # End-to-end integration test across all modules
```

---

## 💻 Local Setup & Run

### 1. Prerequisites
- Python 3.11 recommended (see `.python-version`).
- Webcam access (browser permission for WebRTC; OS permission for Local OpenCV).

### 2. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your keys:
```bash
cp .env.example .env
```
```env
GEMINI_API_KEY=YOUR_GEMINI_API_KEY_HERE
YOUTUBE_API_KEY=YOUR_YOUTUBE_API_KEY_HERE

# Optional WebRTC STUN/TURN overrides (defaults to public Google STUN servers)
# STUN_SERVER=stun:stun.l.google.com:19302,stun:stun1.l.google.com:19302
# TURN_SERVER=turn:your.turn.server:3478
# TURN_USERNAME=your_turn_username
# TURN_CREDENTIAL=your_turn_password
```
If either API key is omitted, rate-limited, or times out, the app automatically falls back to the 79-track curated catalog.

### 4. Start the App
```bash
.venv/bin/streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 🌐 Cloud Deployment (Streamlit Community Cloud)

1. Push the repository to GitHub (`.env` and `.env.example` are gitignored).
2. On [share.streamlit.io](https://share.streamlit.io), create a new app pointing to `app.py`.
3. Under **Advanced settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_gemini_api_key"
   YOUTUBE_API_KEY = "your_youtube_data_api_v3_key"

   # Optional for restrictive/symmetric NATs:
   # STUN_SERVER = "stun:stun.l.google.com:19302,stun:stun1.l.google.com:19302"
   # TURN_SERVER = "turn:your.turn.server:3478"
   # TURN_USERNAME = "your_turn_username"
   # TURN_CREDENTIAL = "your_turn_password"
   ```
   `sync_secrets_to_environ()` in `app.py` automatically mirrors `st.secrets` into `os.environ` at startup.
4. Access the deployed app over **HTTPS** (required by browsers for WebRTC camera access; `localhost` and `127.0.0.1` are exempt).

---

## 🛠️ Troubleshooting

| Issue | Cause | Solution |
| :--- | :--- | :--- |
| **Local OpenCV reports no camera found / denied** | macOS Camera permission not granted to your terminal/host app | Enable Camera access in **System Settings → Privacy & Security → Camera**, or use **Browser Camera (WebRTC)**. |
| **WebRTC stuck connecting or fails remotely** | Non-HTTPS remote URL or symmetric NAT blocking STUN | Serve over `https://` and optionally configure `TURN_SERVER`, `TURN_USERNAME`, and `TURN_CREDENTIAL`. |
| **Gemini response is slow or times out** | Upstream API latency | Gemini calls enforce a 15s HTTP timeout, and the UI watchdog serves 5 verified fallback tracks at 25s. |
| **YouTube/Gemini quota exhausted** | Free-tier limit hit | The app automatically uses the 79-track curated fallback catalog across all 6 languages and 7 emotions. |
| **Duplicate `AVFFrameReceiver` warning on macOS** | Both `opencv-python-headless` and `av` bundle `libavdevice` | Harmless warning from binary wheels; does not prevent normal playback or capture. |

---

## 🧪 Running Tests

```bash
.venv/bin/python test_mood_state_machine.py
.venv/bin/python test_mood_integration.py
.venv/bin/python test_cloud_deployment.py
.venv/bin/python test_worker_ipc.py
.venv/bin/python test_youtube_pipeline.py
.venv/bin/python test_recommendation_quality.py
.venv/bin/python test_e2e_pipeline.py
```

*(Note: `test_recommendation_quality.py` and `test_youtube_pipeline.py` call live Gemini/YouTube APIs when network access and keys are configured. `test_worker_ipc.py` and `test_youtube_pipeline.py` update the JSON reports under `assets/`.)*
