"""
Streamlit Web Application for DeepFace Emotion-Based Music Recommendation.
Uses native OpenCV VideoCapture for real-time camera feed processing,
throttled DeepFace emotion recognition, interactive preference controls,
and embedded AI-powered music previews.
"""

import sys
import os
import queue
import threading
print("CHECKPOINT 1: Starting script execution", flush=True)

import time
import traceback
from typing import Any, Dict, List, Optional, Tuple, Set
import pandas as pd
import numpy as np
import cv2
import streamlit as st
from dotenv import load_dotenv
import av
from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode,
    VideoProcessorBase,
)

load_dotenv()


def sync_secrets_to_environ() -> None:
    """
    Synchronizes Streamlit secrets (st.secrets) into os.environ if not already present.
    Ensures cloud deployments (e.g. Streamlit Community Cloud) expose
    GEMINI_API_KEY, YOUTUBE_API_KEY, and WebRTC STUN/TURN configs to all submodules.
    """
    try:
        if hasattr(st, "secrets"):
            for key in st.secrets:
                val = st.secrets[key]
                if isinstance(val, (str, int, float, bool)) and key not in os.environ:
                    os.environ[key] = str(val)
    except Exception:
        pass


sync_secrets_to_environ()

print("CHECKPOINT 2: Basic imports complete (time, traceback, pandas, numpy, cv2, streamlit, webrtc)", flush=True)


# Page Configuration MUST run before any other Streamlit calls
st.set_page_config(
    page_title="Emotion Music AI v2.0",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="collapsed"
)

print("CHECKPOINT 3: st.set_page_config complete", flush=True)

from ai_recommender import AIRecommenderEngine
from music_player import MusicPlayer
from mood_state_machine import MoodStateMachine, MoodState, EMOTION_EMOJIS
from utils import ensure_assets_directory, setup_logging

setup_logging()
ensure_assets_directory("assets")

# Light Streamlit Design System
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700;800&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

:root {
    --bg-main: #F8FAFC;
    --card-bg: #FFFFFF;
    --border-subtle: #E2E8F0;
    --text-primary: #0F172A;
    --text-secondary: #334155;
    --text-muted: #64748B;
    --accent: #2563EB;
    --accent-hover: #1D4ED8;
    --success: #22C55E;
    --warning: #F59E0B;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-primary);
    font-size: 16px;
    line-height: 1.5;
}

.stApp {
    background-color: var(--bg-main);
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif;
    color: var(--text-primary);
    letter-spacing: 0;
}

.stButton > button {
    border-radius: 12px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 15px !important;
}

.stButton > button[kind="primary"] {
    background: var(--accent) !important;
    border: none !important;
    color: #FFFFFF !important;
}

.stButton > button[kind="primary"]:hover {
    background: var(--accent-hover) !important;
}

div[data-testid="stMetric"] {
    background: var(--card-bg);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 1rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Lazy-load detector instance
@st.cache_resource
def get_detector_instance():
    print("CHECKPOINT [DETECTOR]: Instantiating DeepFaceEmotionDetector", flush=True)
    from emotion_detector import DeepFaceEmotionDetector
    return DeepFaceEmotionDetector(detector_backend="opencv")

music_player = MusicPlayer()
ai_recommender = AIRecommenderEngine(music_player=music_player)


def get_rtc_configuration() -> Dict[str, Any]:
    """
    Constructs WebRTC ICE configuration with STUN and optional TURN servers.
    Priority:
    1. STUN_SERVER from env or st.secrets (comma-separated if multiple)
    2. Public Google STUN servers (default fallback)
    3. Optional TURN_SERVER, TURN_USERNAME, TURN_CREDENTIAL from env or st.secrets
    """
    ice_servers = []

    # 1. STUN Servers
    custom_stun = os.getenv("STUN_SERVER")
    if not custom_stun:
        try:
            if hasattr(st, "secrets") and "STUN_SERVER" in st.secrets:
                custom_stun = str(st.secrets["STUN_SERVER"])
        except Exception:
            pass

    if custom_stun:
        urls = [u.strip() for u in custom_stun.split(",") if u.strip()]
        if urls:
            ice_servers.append({"urls": urls})
    else:
        ice_servers.extend([
            {"urls": ["stun:stun.l.google.com:19302"]},
            {"urls": ["stun:stun1.l.google.com:19302"]},
            {"urls": ["stun:stun2.l.google.com:19302"]},
        ])

    # 2. TURN Servers (Optional, for restrictive symmetric NATs / enterprise firewalls)
    turn_server = os.getenv("TURN_SERVER")
    if not turn_server:
        try:
            if hasattr(st, "secrets") and "TURN_SERVER" in st.secrets:
                turn_server = str(st.secrets["TURN_SERVER"])
        except Exception:
            pass

    if turn_server:
        turn_urls = [u.strip() for u in turn_server.split(",") if u.strip()]
        if turn_urls:
            turn_entry: Dict[str, Any] = {"urls": turn_urls}

            turn_user = os.getenv("TURN_USERNAME")
            if not turn_user:
                try:
                    if hasattr(st, "secrets") and "TURN_USERNAME" in st.secrets:
                        turn_user = str(st.secrets["TURN_USERNAME"])
                except Exception:
                    pass
            if turn_user:
                turn_entry["username"] = turn_user

            turn_cred = os.getenv("TURN_CREDENTIAL")
            if not turn_cred:
                try:
                    if hasattr(st, "secrets") and "TURN_CREDENTIAL" in st.secrets:
                        turn_cred = str(st.secrets["TURN_CREDENTIAL"])
                except Exception:
                    pass
            if turn_cred:
                turn_entry["credential"] = turn_cred

            ice_servers.append(turn_entry)

    return {"iceServers": ice_servers}


class EmotionVideoProcessor(VideoProcessorBase):
    """
    Video processor for WebRTC camera stream.
    Lightweight recv() callback: non-blocking, samples frames at ~1 Hz into a single-frame buffer.
    Dedicated background worker performs inference via existing DeepFaceEmotionDetector / worker subprocess.
    Results are returned to a thread-safe queue for the main Streamlit thread.
    """
    def __init__(self, detector: Optional[Any] = None) -> None:
        self.detector = detector or get_detector_instance()
        self.last_sample_time: float = 0.0
        self.result_queue: queue.Queue = queue.Queue(maxsize=30)
        self.latest_result: Optional[Dict[str, Any]] = None
        self.display_emotion: Optional[str] = None
        self.display_confidence: Optional[float] = None
        self._lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._latest_frame_to_analyze: Optional[Tuple[float, np.ndarray]] = None
        self._running = True

        # Pipeline diagnostic counters
        self.total_webrtc_frames: int = 0
        self.total_sampled_frames: int = 0
        self.total_inferences: int = 0
        self.successful_inferences: int = 0
        self.last_inference_time: float = 0.0
        self.last_inference_latency_ms: float = 0.0
        self._first_frame_logged: bool = False
        self._first_sample_logged: bool = False

        self._inference_thread = threading.Thread(target=self._inference_worker, daemon=True)
        self._inference_thread.start()

    def set_display_emotion(self, emotion: Optional[str], confidence: Optional[float] = None) -> None:
        with self._lock:
            self.display_emotion = emotion
            self.display_confidence = confidence

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        self.total_webrtc_frames += 1

        # 1. Obtain frame and convert to OpenCV BGR numpy array
        img = frame.to_ndarray(format="bgr24")
        if not self._first_frame_logged:
            self._first_frame_logged = True
            shape = getattr(img, "shape", None)
            dtype = getattr(img, "dtype", None)
            ndim = getattr(img, "ndim", None)
            print(f"[WEBRTC] first frame received | shape={shape}, dtype={dtype}, ndim={ndim}", flush=True)

        # WebRTC Frame Format Validation: 3-channel uint8 BGR
        if (
            img is None
            or not isinstance(img, np.ndarray)
            or img.size == 0
            or img.ndim != 3
            or img.shape[2] != 3
        ):
            print(f"[WEBRTC] Warning: Invalid frame format: {type(img)}, shape={getattr(img, 'shape', None)}", file=sys.stderr, flush=True)
            return frame

        # Flip horizontally for natural mirror display
        img = cv2.flip(img, 1)
        current_time = time.time()

        # 2. Sample at approximately 1 Hz (once per second) - keep only latest frame (no unlimited queue)
        if current_time - self.last_sample_time >= 1.0:
            self.last_sample_time = current_time
            self.total_sampled_frames += 1
            if not self._first_sample_logged:
                self._first_sample_logged = True
                print(f"[WEBRTC] first sampled frame | timestamp={current_time:.2f}, total_webrtc={self.total_webrtc_frames}", flush=True)
            with self._frame_lock:
                self._latest_frame_to_analyze = (current_time, img.copy())

        # 3. Fast overlay rendering using latest available inference result
        with self._lock:
            latest = self.latest_result
            display_emo = self.display_emotion
            display_conf = self.display_confidence

        if latest and latest.get("success", False):
            overlay_res = dict(latest)
            if display_emo:
                overlay_res["dominant_emotion"] = display_emo
            if display_conf is not None:
                overlay_res["confidence"] = display_conf
            img = self.detector.draw_emotion_overlay(img, overlay_res)

        # 4. Return immediately to keep video playback smooth (never block waiting for inference)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def _inference_worker(self) -> None:
        """Background thread that picks up sampled frames and invokes the existing emotion detector."""
        print(f"[INFERENCE] worker thread started | tid={threading.get_ident()}", flush=True)
        while self._running:
            item = None
            with self._frame_lock:
                if self._latest_frame_to_analyze is not None:
                    item = self._latest_frame_to_analyze
                    self._latest_frame_to_analyze = None

            if item is not None:
                timestamp, frame_to_analyze = item
                print(f"[INFERENCE] frame submitted | timestamp={timestamp:.2f}, shape={frame_to_analyze.shape}", flush=True)
                t_start = time.perf_counter()
                try:
                    result = self.detector.detect_emotion(frame_to_analyze)
                    self.total_inferences += 1
                    lat_ms = (time.perf_counter() - t_start) * 1000.0
                    self.last_inference_time = time.time()
                    self.last_inference_latency_ms = lat_ms

                    if result.get("success", False):
                        self.successful_inferences += 1
                        with self._lock:
                            self.latest_result = result
                        if not self.result_queue.full():
                            self.result_queue.put_nowait((timestamp, result))
                            emo = result.get("dominant_emotion")
                            conf = result.get("confidence", 0.0)
                            print(f"[RESULT_QUEUE] result enqueued | emotion={emo} ({conf:.1f}%), latency={lat_ms:.1f}ms, qsize={self.result_queue.qsize()}", flush=True)
                        else:
                            try:
                                self.result_queue.get_nowait()
                                self.result_queue.put_nowait((timestamp, result))
                            except Exception:
                                pass
                    else:
                        print(f"[INFERENCE] inference unsuccessful: {result.get('error_message')}", file=sys.stderr, flush=True)
                except Exception as exc:
                    print(f"[EmotionVideoProcessor] Inference error: {exc}", file=sys.stderr, flush=True)

            time.sleep(0.05)

    def stop(self) -> None:
        self._running = False





def get_working_camera():
    """
    Scans camera device indices (0, 1, 2) on macOS and returns the first working OpenCV VideoCapture instance.
    """
    for index in [0, 1, 2]:
        print(f"CHECKPOINT [CAMERA_SCAN]: Testing camera index {index}...", flush=True)
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap = cv2.VideoCapture(index)

        if cap.isOpened():
            ret, test_frame = cap.read()
            print(f"CHECKPOINT [CAMERA_SCAN]: Index {index} isOpened={cap.isOpened()}, ret={ret}, frame_shape={test_frame.shape if ret and test_frame is not None else 'No frame'}", flush=True)
            if ret and test_frame is not None and test_frame.size > 0:
                print(f"CHECKPOINT [CAMERA_SCAN]: Selected working camera index {index}", flush=True)
                return cap, index
            cap.release()
        else:
            print(f"CHECKPOINT [CAMERA_SCAN]: Index {index} could not be opened.", flush=True)

    print("CHECKPOINT [CAMERA_SCAN]: No working camera device found on indices 0, 1, 2.", flush=True)
    return None, -1


# Session State Initialization
if "camera_running" not in st.session_state:
    st.session_state["camera_running"] = False

if "current_emotion" not in st.session_state:
    st.session_state["current_emotion"] = ""

if "confidence" not in st.session_state:
    st.session_state["confidence"] = 0.0

if "emotion_scores" not in st.session_state:
    st.session_state["emotion_scores"] = {
        "Happy": 0.0, "Sad": 0.0, "Angry": 0.0,
        "Fear": 0.0, "Surprise": 0.0, "Neutral": 0.0, "Disgust": 0.0
    }

if "latest_result" not in st.session_state:
    st.session_state["latest_result"] = None

if "history" not in st.session_state:
    st.session_state["history"] = []

if "saved_tracks" not in st.session_state:
    st.session_state["saved_tracks"] = []

if "liked_tracks" not in st.session_state:
    st.session_state["liked_tracks"] = []

if "disliked_tracks" not in st.session_state:
    st.session_state["disliked_tracks"] = []

if "mood_state_machine" not in st.session_state:
    st.session_state["mood_state_machine"] = MoodStateMachine(
        initial_window_seconds=25.0,
        stability_threshold_seconds=20.0,
        min_confidence=30.0
    )

if "recommended_tracks" not in st.session_state:
    st.session_state["recommended_tracks"] = []

if "recommendation_data" not in st.session_state:
    st.session_state["recommendation_data"] = {}

if "recommended_song_ids" not in st.session_state:
    st.session_state["recommended_song_ids"] = set()

if "recommended_song_titles" not in st.session_state:
    st.session_state["recommended_song_titles"] = set()

if "recommendation_instance_id" not in st.session_state:
    st.session_state["recommendation_instance_id"] = "initial"

if "rec_job" not in st.session_state:
    st.session_state["rec_job"] = None

print("CHECKPOINT 4: Session state initialized with MoodStateMachine and deduplication sets", flush=True)


# AI Insight Generator Helper (Non-technical)
def get_friendly_ai_insight(emotion: str, confidence: float) -> str:
    if not emotion:
        return "Initialize camera stream to discover your mood."
    
    insights = {
        "Happy": "Your expression appears relaxed, positive, and cheerful.",
        "Sad": "Your facial features reflect a gentle, quiet, and reflective state.",
        "Angry": "Your expression shows strong focus, intensity, or determination.",
        "Fear": "Your facial cues signal heightened awareness or alertness.",
        "Surprise": "Your expression indicates wonder, curiosity, or surprise.",
        "Neutral": "Your face is calm, balanced, and composed.",
        "Disgust": "Your expression shows mild aversion or critical focus."
    }
    return insights.get(emotion, "Your mood is being analyzed in real time.")


def render_mood_summary() -> None:
    st.caption("Live emotion analysis & mood stability tracking")
    msm: MoodStateMachine = st.session_state.get("mood_state_machine")
    if msm is None:
        return

    cur_rec = msm.current_recommendation_emotion
    cur_conf = msm.latest_confidence
    scores = msm.latest_scores if msm.latest_scores else st.session_state.get("emotion_scores", {})
    current_time = time.time()
    progress_ratio, cur_sec, target_sec = msm.get_stability_progress(current_time)

    # Status icon resolution
    status_icon = "🎵"
    if "Analyzing" in msm.status_message:
        status_icon = "🔍"
    elif "Updating" in msm.status_message:
        status_icon = "🔄"
    elif "Monitoring" in msm.status_message:
        status_icon = "⏳"
    elif "Stable" in msm.status_message:
        status_icon = "🧘"

    # Instantaneous live emotion display — visible in all states to confirm DeepFace detection in real time
    inst_emotion = getattr(msm, "latest_detected_emotion", "") or getattr(msm, "latest_emotion", "") or st.session_state.get("current_emotion", "")
    inst_conf = msm.latest_confidence if getattr(msm, "latest_confidence", 0.0) > 0 else st.session_state.get("confidence", 0.0)
    if inst_emotion:
        inst_emoji = EMOTION_EMOJIS.get(inst_emotion, "👤")
        st.metric("Live Detected Face", f"{inst_emoji} {inst_emotion.upper()} ({inst_conf:.1f}%)")

    if msm.state == MoodState.INITIAL_ANALYSIS:
        st.metric("Status", f"🔍 {msm.status_message}")
        st.metric("Initial Baseline", f"{cur_sec} / {target_sec} seconds")
        st.progress(progress_ratio)
        st.caption("Analyzing initial mood baseline for 25 seconds before generating recommendations.")
    elif cur_rec:
        rec_emoji = EMOTION_EMOJIS.get(cur_rec, "🎵")
        st.metric("Current Mood", f"{rec_emoji} {cur_rec.upper()}")
        st.metric("Recommendation Based On", f"{rec_emoji} {cur_rec.upper()}")

        # Display candidate mood if evaluating a change
        if msm.state == MoodState.CANDIDATE_MOOD and msm.candidate_emotion:
            cand_emoji = EMOTION_EMOJIS.get(msm.candidate_emotion, "🎵")
            st.metric("Possible Mood Change", f"{cand_emoji} {msm.candidate_emotion.upper()}")
            st.metric("Stability", f"{cur_sec} / {target_sec} seconds")
            st.progress(progress_ratio)

        st.metric("Status", f"{status_icon} {msm.status_message}")
        if msm.mood_trend and msm.mood_trend != "Mood Stable":
            trend_icon = "📈" if msm.mood_trend == "Improving Mood" else "📉"
            st.caption(f"{trend_icon} **{msm.mood_trend}** (Informational — requires 20s continuous stability to update songs)")

        ai_insight = get_friendly_ai_insight(cur_rec, cur_conf)
        st.caption(ai_insight)
    elif st.session_state["camera_running"]:
        st.info("Collecting the first 25-second emotion window.")
    else:
        st.info("Start the camera stream to begin a 25-second emotion window.")

    st.write("Emotion Spectrum")
    all_emotions = ["Happy", "Sad", "Angry", "Fear", "Surprise", "Neutral", "Disgust"]
    for emo in all_emotions:
        val = float(scores.get(emo, 0.0))
        emo_icon = EMOTION_EMOJIS.get(emo, "•")
        st.caption(f"{emo_icon} {emo.upper()} · {val:.1f}%")
        st.progress(min(max(val / 100.0, 0.0), 1.0))


def render_header() -> None:
    st.title("Emotion Music AI")
    st.caption("Understand your emotions and discover music that matches your mood.")


def render_camera():
    st.subheader("Live Camera")

    # Camera Mode Selector
    cam_mode = st.radio(
        "Camera Mode",
        [
            "🌐 Browser Camera (WebRTC) — Recommended for Cloud & Remote Browsers",
            "💻 Local OpenCV Camera (Direct Hardware Access for Local Dev)"
        ],
        index=0 if st.session_state.get("camera_mode") != "opencv" else 1,
        key="camera_mode_selector",
        help="Use 'Browser Camera (WebRTC)' for deployment to Streamlit Community Cloud or remote users. Use 'Local OpenCV Camera' only for direct local hardware access."
    )
    is_webrtc = "WebRTC" in cam_mode

    col_cam, col_mood = st.columns([1.5, 1.0])

    frame_slot = None
    webrtc_ctx = None

    with col_cam:
        if is_webrtc:
            st.caption("Real-time browser webcam stream via WebRTC with isolated ~1 Hz DeepFace inference.")
            rtc_config = get_rtc_configuration()
            detector = get_detector_instance()

            webrtc_ctx = webrtc_streamer(
                key="browser_emotion_camera",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=rtc_config,
                video_processor_factory=lambda: EmotionVideoProcessor(detector=detector),
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
            )

            if not (webrtc_ctx and webrtc_ctx.state.playing):
                st.info("Browser camera is inactive. Click **START** above to grant camera access and begin emotion analysis.")
        else:
            st.caption("Direct server-side OpenCV hardware camera capture.")
            col_b1, col_b2 = st.columns(2)
            with col_b1:
                if st.button("Start Camera", key="camera_start_button", width="stretch", type="primary", disabled=st.session_state["camera_running"]):
                    st.session_state["camera_running"] = True
            with col_b2:
                if st.button("Stop Stream", key="camera_stop_button", width="stretch"):
                    st.session_state["camera_running"] = False
                    st.session_state["latest_result"] = None

            frame_slot = st.empty()
            if not st.session_state["camera_running"]:
                frame_slot.info("Camera feed is off. Click **Start Camera** to analyze facial expressions.")

    with col_mood:
        mood_slot = st.empty()
        with mood_slot.container():
            render_mood_summary()

    return is_webrtc, webrtc_ctx, frame_slot, mood_slot



def render_recommendations():
    st.subheader("Recommended Music")
    st.caption("Tailored playlists matched to your current mood")

    col_f1, col_f2, col_f3, col_f4 = st.columns([1.2, 1.2, 1.0, 0.8])
    with col_f1:
        lang = st.selectbox(
            "Target Language",
            ["Multilingual (All Languages)", "Telugu", "Hindi", "Tamil", "Malayalam", "Kannada", "English"],
            key="target_language"
        )
    with col_f2:
        artist = st.text_input("Target Artist", placeholder="e.g. Sid Sriram, Arijit Singh", key="target_artist")
    with col_f3:
        genre = st.selectbox("Preferred Genre", ["Any", "Pop", "Rock", "Hip-Hop", "Jazz", "Classical", "Acoustic", "Lo-Fi", "EDM", "Metal"], key="preferred_genre")
    with col_f4:
        st.write("")
        msm_check: Optional[MoodStateMachine] = st.session_state.get("mood_state_machine")
        locked_mood = msm_check.current_recommendation_emotion if msm_check else None
        if st.button(
            "Apply Filters",
            key="apply_filters_button",
            width="stretch",
            disabled=not bool(locked_mood),
            help="Regenerate 5 recommendations immediately using your current mood and selected filters."
        ):
            msm_check.should_generate_recommendation = True
            msm_check.recommendation_reason = "manual_filter_refresh"
            msm_check.recommendation_count += 1

    links_slot = st.empty()
    with links_slot.container():
        render_recommendation_links()

    return links_slot


def render_recommendation_links() -> None:
    rec_data = st.session_state.get("recommendation_data", {})
    tracks = st.session_state.get("recommended_tracks", [])
    rec_job = st.session_state.get("rec_job")

    if rec_job and not rec_job.get("done", False):
        elapsed_s = int(max(0.0, time.time() - rec_job.get("started_at", time.time())))
        st.info(
            f"Fetching 5 verified recommendations for **{rec_job.get('emotion', 'your mood')}** "
            f"({elapsed_s}s) while the camera stays live..."
        )

    if not tracks:
        if rec_job and not rec_job.get("done", False):
            return
        if st.session_state.get("camera_running", False):
            st.info("Analyzing initial 25-second emotion window before generating recommendations...")
        else:
            st.info("Start the camera stream to begin the initial 25-second emotion analysis.")
        return

    st.write("AI Insight")
    if rec_data.get("mood_summary"):
        st.caption(rec_data["mood_summary"])
    if rec_data.get("ai_insight"):
        st.caption(rec_data["ai_insight"])

    if rec_data.get("error_message"):
        st.warning("AI song recommendations are temporarily unavailable.")

    st.write("Recommended Songs (5 Verified)")
    recommendation_id = st.session_state.get("recommendation_instance_id", "initial")
    for index, track in enumerate(tracks[:5]):
        render_track_player(track, index, recommendation_id)


def render_track_player(track: Dict[str, Any], index: int, recommendation_id: str) -> None:
    title = track.get("title", "Unknown Title")
    artist = track.get("artist", "Unknown Artist")
    lang = track.get("language", "")
    genre = track.get("genre", "")
    video_id = track.get("youtube_video_id", "")
    youtube_url = track.get("youtube_url", "") or (f"https://www.youtube.com/watch?v={video_id}" if video_id else "")
    channel = track.get("channel_title", "")
    track_key = get_track_widget_key(track, index, recommendation_id)

    # Embedded YouTube Video + Audio Player
    if video_id:
        st.video(youtube_url)
    else:
        st.warning("YouTube video unavailable.")

    col_song, col_actions = st.columns([3, 1])
    with col_song:
        st.write(f"**{title}**")
        meta = [artist]
        if lang and lang.lower() not in ("any", "multilingual", "all languages", "multilingual (all languages)"):
            meta.append(lang.capitalize())
        if genre:
            meta.append(genre)
        if channel:
            meta.append(channel)
        meta.append("✅ Verified")
        st.caption(" · ".join(meta))

    with col_actions:
        action_cols = st.columns(3)
        with action_cols[0]:
            if st.button("💾", key=f"save_{track_key}", help="Save Track"):
                add_unique_track("saved_tracks", track, "save")
                st.toast(f"Saved '{title}' to collection!")
        with action_cols[1]:
            if st.button("❤️", key=f"like_{track_key}", help="Like Track"):
                add_unique_track("liked_tracks", track, "like")
                st.toast(f"Liked '{title}'!")
        with action_cols[2]:
            if st.button("👎", key=f"dislike_{track_key}", help="Dislike Track"):
                add_unique_track("disliked_tracks", track, "dislike")
                st.toast(f"Marked '{title}' as disliked.")


def add_unique_track(collection_name: str, track: Dict[str, Any], action: str = "save") -> None:
    collection = st.session_state[collection_name]
    track_id = get_track_identity(track)
    if not any(item.get("_track_key") == track_id for item in collection):
        saved_track = dict(track)
        saved_track["_track_key"] = track_id
        saved_track["action"] = action
        saved_track["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        msm_obj: Optional[MoodStateMachine] = st.session_state.get("mood_state_machine")
        locked_emo = msm_obj.current_recommendation_emotion if msm_obj else None
        saved_track["emotion"] = locked_emo or st.session_state.get("current_emotion", "Unknown")
        saved_track["genre"] = st.session_state.get("preferred_genre", "Any")
        saved_track["language"] = track.get("language") or st.session_state.get("target_language", "Any")
        saved_track["youtube_video_id"] = track.get("youtube_video_id", "")
        collection.append(saved_track)


def get_track_widget_key(track: Dict[str, Any], index: int, recommendation_id: str) -> str:
    raw_key = track.get("youtube_video_id") or f"{track.get('title', '')}-{track.get('artist', '')}-{index}"
    return f"{sanitize_key(recommendation_id)}_{index}_{sanitize_key(raw_key)}"


def get_track_identity(track: Dict[str, Any]) -> str:
    raw_key = track.get("youtube_video_id") or f"{track.get('title', '')}-{track.get('artist', '')}"
    return sanitize_key(raw_key)


def sanitize_key(value: Any) -> str:
    return str(value).replace(" ", "_").replace("/", "_")


def get_current_time_of_day() -> str:
    hour = int(time.strftime("%H"))
    if 5 <= hour < 12:
        return "Morning"
    if 12 <= hour < 17:
        return "Afternoon"
    if 17 <= hour < 21:
        return "Evening"
    return "Night"


def render_history() -> None:
    st.subheader("Emotion Recommendation Timeline")
    st.caption("Records initial 25-second baseline and every confirmed 20-second stable mood change.")

    msm: MoodStateMachine = st.session_state.get("mood_state_machine")
    timeline = msm.get_timeline() if msm else []
    if timeline:
        timeline_rows = []
        for item in timeline:
            emotion = item.get("new_emotion", "")
            prev = item.get("previous_emotion") or "None (Initial Baseline)"
            emoji = EMOTION_EMOJIS.get(emotion, "🎵")
            reason_label = {
                "initial_25_second_analysis": "Initial 25s Baseline",
                "20_second_stable_mood_change": "20s Stable Mood Change",
                "manual_filter_refresh": "Manual Filter Refresh",
            }.get(item.get("reason", ""), "Mood Update")
            timeline_rows.append({
                "Time": item.get("timestamp", ""),
                "Dominant Mood": f"{emoji} {emotion}",
                "Previous Mood": prev,
                "Reason": reason_label,
                "Update #": item.get("recommendation_count", 1)
            })
        st.dataframe(pd.DataFrame(timeline_rows), width="stretch")
    else:
        st.caption("No recommendation updates recorded yet.")


def render_saved_tracks() -> None:
    """Renders user feedback collections: Saved, Liked, and Disliked tracks."""
    saved = st.session_state.get("saved_tracks", [])
    liked = st.session_state.get("liked_tracks", [])
    disliked = st.session_state.get("disliked_tracks", [])

    st.subheader("Your Collection & Feedback")
    st.caption("Tracks you saved, liked, or disliked during this session.")

    if not saved and not liked and not disliked:
        st.caption("No tracks saved or rated yet. Use 💾, ❤️, or 👎 on any recommended song.")
        return

    tab_saved, tab_liked, tab_disliked = st.tabs([
        f"💾 Saved ({len(saved)})",
        f"❤️ Liked ({len(liked)})",
        f"👎 Disliked ({len(disliked)})",
    ])

    def _render_collection_table(items: List[Dict[str, Any]], empty_msg: str) -> None:
        if not items:
            st.caption(empty_msg)
            return
        rows = []
        for item in items:
            vid = item.get("youtube_video_id", "")
            url = item.get("youtube_url") or (f"https://www.youtube.com/watch?v={vid}" if vid else "")
            rows.append({
                "Title": item.get("title", "Unknown"),
                "Artist": item.get("artist", "Unknown"),
                "Language": item.get("language", ""),
                "Mood": item.get("emotion", ""),
                "Genre": item.get("genre", ""),
                "Saved At": item.get("timestamp", ""),
                "YouTube": url,
            })
        st.dataframe(
            pd.DataFrame(rows),
            width="stretch",
            hide_index=True,
            column_config={"YouTube": st.column_config.LinkColumn("YouTube", display_text="Open")},
        )

    with tab_saved:
        _render_collection_table(saved, "No saved tracks yet.")
    with tab_liked:
        _render_collection_table(liked, "No liked tracks yet.")
    with tab_disliked:
        _render_collection_table(disliked, "No disliked tracks yet.")


def render_diagnostics(is_webrtc: bool, webrtc_ctx: Any) -> None:
    """Collapsible diagnostics panel showing live pipeline health and metrics."""
    with st.expander("🛠️ Diagnostics & Pipeline Health", expanded=False):
        d_col1, d_col2, d_col3 = st.columns(3)
        detector = get_detector_instance()
        msm: MoodStateMachine = st.session_state.get("mood_state_machine")
        processor = getattr(webrtc_ctx, "video_processor", None) if (is_webrtc and webrtc_ctx) else None

        with d_col1:
            st.markdown("**Camera & WebRTC**")
            mode_str = "Browser WebRTC" if is_webrtc else "Local OpenCV"
            st.write(f"• **Mode**: {mode_str}")
            if is_webrtc and webrtc_ctx:
                is_playing = getattr(getattr(webrtc_ctx, "state", None), "playing", False)
                st.write(f"• **Stream Playing**: {is_playing}")
            if processor:
                st.write(f"• **WebRTC Frames**: {processor.total_webrtc_frames}")
                st.write(f"• **Sampled Frames**: {processor.total_sampled_frames}")

        with d_col2:
            st.markdown("**Inference & Worker**")
            w_pid = detector.worker_pid
            st.write(f"• **Worker PID**: {w_pid if w_pid else 'Not started'}")
            st.write(f"• **Worker Crashes**: {detector.worker_crashes}")
            st.write(f"• **Worker Recoveries**: {detector.worker_recoveries}")
            if processor:
                st.write(f"• **Inferences**: {processor.total_inferences} ({processor.successful_inferences} ok)")
                st.write(f"• **Latency**: {processor.last_inference_latency_ms:.1f} ms")
                st.write(f"• **Result Queue Size**: {processor.result_queue.qsize()}")

        with d_col3:
            st.markdown("**Mood State Machine**")
            if msm:
                st.write(f"• **State**: `{msm.state.value}`")
                st.write(f"• **Locked Mood**: {msm.current_recommendation_emotion or 'None (Baseline)'}")
                st.write(f"• **25s Baseline Samples**: {len(msm.initial_observations)}")
                st.write(f"• **Recommendations**: {msm.recommendation_count}")


def refresh_live_sections(
    mood_slot: Any,
    recommendation_links_slot: Any,
    history_slot: Any,
    diagnostics_slot: Optional[Any] = None,
    is_webrtc: bool = True,
    webrtc_ctx: Any = None
) -> None:
    mood_slot.empty()
    with mood_slot.container():
        render_mood_summary()
    recommendation_links_slot.empty()
    with recommendation_links_slot.container():
        render_recommendation_links()
    history_slot.empty()
    with history_slot.container():
        render_history()
    if diagnostics_slot is not None:
        diagnostics_slot.empty()
        with diagnostics_slot.container():
            render_diagnostics(is_webrtc, webrtc_ctx)


def _run_recommendation_job(
    emotion: str,
    confidence: float,
    lang: str,
    selected_genre: str,
    artist: str,
    time_of_day: str,
    exclude_vids: Set[str],
    exclude_titles: Set[str],
    liked_titles: Set[str],
    disliked_titles: Set[str],
) -> Dict[str, Any]:
    """Thread-safe recommendation worker (does not access st.session_state)."""
    rec_data = ai_recommender.recommend(
        dominant_emotion=emotion,
        confidence=confidence,
        language=lang,
        genre=selected_genre,
        artist=artist,
        current_time_of_day=time_of_day,
        exclude_video_ids=exclude_vids,
        exclude_titles=exclude_titles,
        liked_titles=liked_titles,
        disliked_titles=disliked_titles,
    )

    tracks = rec_data.get("tracks", [])
    if len(tracks) < 5:
        fallback_data = ai_recommender._generate_fallback_recommendations(
            dominant_emotion=emotion,
            confidence=confidence,
            language=lang,
            genre=selected_genre,
            artist=artist,
            reason="Top-up to guarantee 5 verified tracks",
            exclude_video_ids=exclude_vids,
            exclude_titles=exclude_titles | disliked_titles,
        )
        seen_ids = {t.get("youtube_video_id") for t in tracks if t.get("youtube_video_id")}
        for ft in fallback_data.get("tracks", []):
            if ft.get("youtube_video_id") and ft["youtube_video_id"] not in seen_ids:
                tracks.append(ft)
                seen_ids.add(ft["youtube_video_id"])
            if len(tracks) == 5:
                break

    rec_data["tracks"] = tracks[:5]
    return rec_data


def _apply_recommendation_result(
    rec_data: Dict[str, Any],
    emotion: str,
    rec_count: int,
    mood_slot: Any,
    recommendation_links_slot: Any,
    history_slot: Any,
    diagnostics_slot: Optional[Any],
    is_webrtc: bool,
    webrtc_ctx: Any,
) -> None:
    """Applies a finished recommendation payload onto Streamlit session state and refreshes UI."""
    for t in rec_data.get("tracks", []):
        if t.get("youtube_video_id"):
            st.session_state["recommended_song_ids"].add(t["youtube_video_id"])
        if t.get("title"):
            st.session_state["recommended_song_titles"].add(t["title"].lower().strip())

    print(
        f"[RECOMMENDATION] Generated {len(rec_data.get('tracks', []))} verified songs "
        f"(total seen in session={len(st.session_state['recommended_song_ids'])})",
        flush=True
    )

    st.session_state["recommendation_data"] = rec_data
    st.session_state["recommended_tracks"] = rec_data.get("tracks", [])
    st.session_state["recommendation_instance_id"] = f"{emotion}_{int(time.time())}_{rec_count}"
    refresh_live_sections(mood_slot, recommendation_links_slot, history_slot, diagnostics_slot, is_webrtc, webrtc_ctx)


def update_recommendations_if_triggered(
    mood_slot: Any,
    recommendation_links_slot: Any,
    history_slot: Any,
    diagnostics_slot: Optional[Any] = None,
    is_webrtc: bool = True,
    webrtc_ctx: Any = None,
    async_mode: bool = False,
) -> bool:
    # 1. Finalize any completed or timed-out background recommendation job first (main thread only)
    active_job = st.session_state.get("rec_job")
    if active_job is not None:
        if active_job.get("done", False):
            st.session_state["rec_job"] = None
            rec_data = active_job.get("rec_data")
            if rec_data is not None:
                _apply_recommendation_result(
                    rec_data=rec_data,
                    emotion=active_job["emotion"],
                    rec_count=active_job["rec_count"],
                    mood_slot=mood_slot,
                    recommendation_links_slot=recommendation_links_slot,
                    history_slot=history_slot,
                    diagnostics_slot=diagnostics_slot,
                    is_webrtc=is_webrtc,
                    webrtc_ctx=webrtc_ctx,
                )
                return True
        else:
            elapsed = time.time() - active_job.get("started_at", time.time())
            if elapsed >= 25.0:
                print(
                    f"[RECOMMENDATION] Background job timed out after {elapsed:.1f}s for "
                    f"{active_job.get('emotion')}. Serving verified catalog fallback immediately.",
                    flush=True
                )
                active_job["timed_out"] = True
                st.session_state["rec_job"] = None
                fb_data = ai_recommender._generate_fallback_recommendations(
                    dominant_emotion=active_job["emotion"],
                    confidence=active_job.get("confidence", 0.0),
                    language=active_job.get("lang", ""),
                    genre=active_job.get("selected_genre", ""),
                    artist=active_job.get("artist", ""),
                    reason=f"Live AI request exceeded {int(elapsed)}s; served verified fallback tracks.",
                    exclude_video_ids=active_job.get("exclude_vids", set()),
                    exclude_titles=active_job.get("exclude_titles", set()) | active_job.get("disliked_titles", set()),
                )
                _apply_recommendation_result(
                    rec_data=fb_data,
                    emotion=active_job["emotion"],
                    rec_count=active_job["rec_count"],
                    mood_slot=mood_slot,
                    recommendation_links_slot=recommendation_links_slot,
                    history_slot=history_slot,
                    diagnostics_slot=diagnostics_slot,
                    is_webrtc=is_webrtc,
                    webrtc_ctx=webrtc_ctx,
                )
                return True

            # Refresh elapsed status text once per second without blocking the video loop
            if time.time() - active_job.get("last_ui_refresh", 0.0) >= 1.0:
                active_job["last_ui_refresh"] = time.time()
                recommendation_links_slot.empty()
                with recommendation_links_slot.container():
                    render_recommendation_links()
            return False

    msm: MoodStateMachine = st.session_state.get("mood_state_machine")
    if msm is None or not msm.should_generate_recommendation:
        return False

    trigger = msm.consume_recommendation_trigger()
    if not trigger:
        return False

    emotion = trigger["emotion"]
    confidence = trigger["confidence"]
    reason = trigger["reason"]
    rec_count = int(msm.recommendation_count)

    raw_lang = st.session_state.get("target_language", "Multilingual (All Languages)")
    lang = "" if raw_lang == "Multilingual (All Languages)" else raw_lang
    artist = st.session_state.get("target_artist", "")
    genre = st.session_state.get("preferred_genre", "Any")
    selected_genre = "" if genre == "Any" else genre

    st.session_state["current_emotion"] = emotion
    st.session_state["confidence"] = confidence

    exclude_vids = set(st.session_state.get("recommended_song_ids", set()))
    exclude_titles = set(st.session_state.get("recommended_song_titles", set()))
    liked_titles = {t.get("title", "") for t in st.session_state.get("liked_tracks", []) if t.get("title")}
    disliked_titles = {t.get("title", "") for t in st.session_state.get("disliked_tracks", []) if t.get("title")}
    time_of_day = get_current_time_of_day()

    print(
        f"[RECOMMENDATION] Generating recommendations for {emotion} "
        f"(reason={reason}, async={async_mode}, excluded_vids={len(exclude_vids)}, "
        f"likes={len(liked_titles)}, dislikes={len(disliked_titles)})",
        flush=True
    )

    if async_mode:
        now = time.time()
        job: Dict[str, Any] = {
            "done": False,
            "timed_out": False,
            "started_at": now,
            "last_ui_refresh": now,
            "emotion": emotion,
            "confidence": confidence,
            "lang": lang,
            "selected_genre": selected_genre,
            "artist": artist,
            "exclude_vids": exclude_vids,
            "exclude_titles": exclude_titles,
            "disliked_titles": disliked_titles,
            "rec_count": rec_count,
            "rec_data": None,
            "error": None,
        }
        st.session_state["rec_job"] = job

        def _worker() -> None:
            try:
                job["rec_data"] = _run_recommendation_job(
                    emotion=emotion,
                    confidence=confidence,
                    lang=lang,
                    selected_genre=selected_genre,
                    artist=artist,
                    time_of_day=time_of_day,
                    exclude_vids=exclude_vids,
                    exclude_titles=exclude_titles,
                    liked_titles=liked_titles,
                    disliked_titles=disliked_titles,
                )
            except Exception as exc:
                job["error"] = str(exc)
                print(f"[RECOMMENDATION] Background job error: {exc}", file=sys.stderr, flush=True)
            finally:
                job["done"] = True

        threading.Thread(target=_worker, daemon=True).start()
        recommendation_links_slot.empty()
        with recommendation_links_slot.container():
            render_recommendation_links()
        return False

    # Synchronous path (manual Apply Filters click when not in camera loop)
    with st.spinner(f"Fetching 5 verified recommendations for {emotion}..."):
        rec_data = _run_recommendation_job(
            emotion=emotion,
            confidence=confidence,
            lang=lang,
            selected_genre=selected_genre,
            artist=artist,
            time_of_day=time_of_day,
            exclude_vids=exclude_vids,
            exclude_titles=exclude_titles,
            liked_titles=liked_titles,
            disliked_titles=disliked_titles,
        )
    _apply_recommendation_result(
        rec_data=rec_data,
        emotion=emotion,
        rec_count=rec_count,
        mood_slot=mood_slot,
        recommendation_links_slot=recommendation_links_slot,
        history_slot=history_slot,
        diagnostics_slot=diagnostics_slot,
        is_webrtc=is_webrtc,
        webrtc_ctx=webrtc_ctx,
    )
    return True




def get_display_overlay_result(raw_result: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not raw_result or not raw_result.get("success", False):
        return raw_result

    msm: MoodStateMachine = st.session_state.get("mood_state_machine")
    cur_rec = msm.current_recommendation_emotion if msm else None
    if not cur_rec:
        return raw_result

    overlay_result = dict(raw_result)
    overlay_result["dominant_emotion"] = cur_rec
    overlay_result["confidence"] = st.session_state.get("confidence", 0.0)
    return overlay_result


render_header()
is_webrtc, webrtc_ctx, frame_placeholder, mood_placeholder = render_camera()
recommendation_links_placeholder = render_recommendations()
history_placeholder = st.empty()
with history_placeholder.container():
    render_history()
collection_placeholder = st.empty()
with collection_placeholder.container():
    render_saved_tracks()
diagnostics_placeholder = st.empty()
with diagnostics_placeholder.container():
    render_diagnostics(is_webrtc, webrtc_ctx)

# Handle immediate manual filter refresh outside camera loop as well
update_recommendations_if_triggered(
    mood_placeholder,
    recommendation_links_placeholder,
    history_placeholder,
    diagnostics_placeholder,
    is_webrtc,
    webrtc_ctx
)

print("CHECKPOINT 5: UI components rendered", flush=True)

if is_webrtc:
    if webrtc_ctx and webrtc_ctx.state.playing:
        st.session_state["camera_running"] = True
        msm: MoodStateMachine = st.session_state.get("mood_state_machine")
        last_ui_update_time = 0.0

        while webrtc_ctx.state.playing:
            # Drain detection queue from WebRTC background worker
            if webrtc_ctx.video_processor:
                # Update display emotion on processor so overlay reflects current recommendation mood
                if msm:
                    webrtc_ctx.video_processor.set_display_emotion(
                        msm.current_recommendation_emotion,
                        st.session_state.get("confidence", 0.0)
                    )

                while not webrtc_ctx.video_processor.result_queue.empty():
                    try:
                        detect_time, result = webrtc_ctx.video_processor.result_queue.get_nowait()
                        emo = result.get("dominant_emotion", "")
                        conf = result.get("confidence", 0.0)
                        print(f"[STREAMLIT] result dequeued | emotion={emo} ({conf:.1f}%)", flush=True)
                        st.session_state["latest_result"] = result
                        st.session_state["current_emotion"] = emo
                        st.session_state["confidence"] = conf
                        st.session_state["emotion_scores"] = result.get("emotion_scores", {})

                        if msm:
                            msm.add_detection(
                                emotion=emo,
                                confidence=conf,
                                timestamp=detect_time,
                                scores=result.get("emotion_scores", {})
                            )
                            print(
                                f"[MOOD] detection accepted | emotion={emo} ({conf:.1f}%) | "
                                f"state={msm.state.value} | status={msm.status_message}",
                                flush=True
                            )
                    except queue.Empty:
                        break

            # Check if recommendation update was triggered (non-blocking inside camera loop)
            update_recommendations_if_triggered(
                mood_placeholder,
                recommendation_links_placeholder,
                history_placeholder,
                diagnostics_placeholder,
                is_webrtc,
                webrtc_ctx,
                async_mode=True,
            )

            # Update live UI slots periodically (~0.5s) for progress bar and timeline
            current_time = time.time()
            if current_time - last_ui_update_time >= 0.5:
                mood_placeholder.empty()
                with mood_placeholder.container():
                    render_mood_summary()
                history_placeholder.empty()
                with history_placeholder.container():
                    render_history()
                diagnostics_placeholder.empty()
                with diagnostics_placeholder.container():
                    render_diagnostics(is_webrtc, webrtc_ctx)
                last_ui_update_time = current_time

            # Safety check: if worker is stopped or peer connection closed
            worker = webrtc_ctx._get_worker() if hasattr(webrtc_ctx, "_get_worker") else None
            if worker is not None and hasattr(worker, "pc") and worker.pc is not None:
                if worker.pc.connectionState in ("closed", "failed"):
                    break

            time.sleep(0.1)
    else:
        st.session_state["camera_running"] = False
else:
    # Continuous OpenCV Video Loop when Camera is Active (Local Dev Mode)
    if st.session_state["camera_running"]:
        print("CHECKPOINT 6: Entering camera loop", flush=True)
        detector = get_detector_instance()
        cap, cam_idx = get_working_camera()

        if cap is None or not cap.isOpened():
            st.error("Error: Unable to access any camera device (indices 0, 1, 2). Please check macOS system camera permissions.")
            st.session_state["camera_running"] = False
        else:
            last_analysis_time = 0.0
            last_ui_update_time = 0.0

            while st.session_state["camera_running"]:
                ret, frame = cap.read()

                if not ret or frame is None:
                    print("CHECKPOINT [CAMERA_LOOP]: Camera read ret=False or frame=None. Exiting camera loop.", flush=True)
                    st.warning("Camera stream interrupted.")
                    st.session_state["camera_running"] = False
                    break

                display_frame = cv2.flip(frame, 1)
                current_time = time.time()

                # Throttled DeepFace analysis every 1.0 second (1000 ms)
                if current_time - last_analysis_time >= 1.0:
                    try:
                        result = detector.detect_emotion(display_frame)
                        if result.get("success", False):
                            st.session_state["latest_result"] = result
                            st.session_state["current_emotion"] = result.get("dominant_emotion", "")
                            st.session_state["confidence"] = result.get("confidence", 0.0)
                            st.session_state["emotion_scores"] = result.get("emotion_scores", {})

                            msm: MoodStateMachine = st.session_state["mood_state_machine"]
                            msm.add_detection(
                                emotion=result.get("dominant_emotion", ""),
                                confidence=result.get("confidence", 0.0),
                                timestamp=current_time,
                                scores=result.get("emotion_scores", {})
                            )
                            print(f"Emotion: {result.get('dominant_emotion', '')} ({result.get('confidence', 0.0):.1f}%) | State: {msm.state.value} | Status: {msm.status_message}", flush=True)
                        else:
                            print(f"DeepFace result: {result.get('error_message')}", flush=True)
                    except Exception as exc:
                        print("EXCEPTIONAL TRACEBACK IN DEEPFACE:", flush=True)
                        traceback.print_exc()
                    last_analysis_time = current_time

                # Check if recommendation update was triggered (non-blocking inside camera loop)
                update_recommendations_if_triggered(
                    mood_placeholder,
                    recommendation_links_placeholder,
                    history_placeholder,
                    diagnostics_placeholder,
                    is_webrtc,
                    webrtc_ctx,
                    async_mode=True,
                )

                # Update live UI slots periodically (~1s) to show timer/progress updates
                if current_time - last_ui_update_time >= 1.0:
                    mood_placeholder.empty()
                    with mood_placeholder.container():
                        render_mood_summary()
                    history_placeholder.empty()
                    with history_placeholder.container():
                        render_history()
                    diagnostics_placeholder.empty()
                    with diagnostics_placeholder.container():
                        render_diagnostics(is_webrtc, webrtc_ctx)
                    last_ui_update_time = current_time

                # Overlay bounding box from latest prediction
                latest_res = st.session_state.get("latest_result", None)
                if latest_res and frame_placeholder is not None:
                    display_frame = detector.draw_emotion_overlay(
                        display_frame,
                        get_display_overlay_result(latest_res)
                    )

                # Render frame in Streamlit
                if frame_placeholder is not None:
                    frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(frame_rgb, channels="RGB", width="stretch")

                time.sleep(0.03)

            cap.release()

