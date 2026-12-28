"""
Host-side Emotion Detector Module using Subprocess Worker for DeepFace.
Manages a persistent, isolated background worker process over stdin/stdout IPC.
Completely eliminates TensorFlow C++ OpenMP/Eigen mutex deadlocks inside Streamlit thread pools.
Provides timeout guards, automatic crash detection, worker self-healing, and atomic fallback.
"""

import atexit
import json
import logging
import os
import select
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Optional
import cv2
import numpy as np

logger = logging.getLogger(__name__)

EMOTION_KEYS: Dict[str, str] = {
    "happy": "Happy",
    "sad": "Sad",
    "angry": "Angry",
    "fear": "Fear",
    "surprise": "Surprise",
    "neutral": "Neutral",
    "disgust": "Disgust"
}


class DeepFaceEmotionDetector:
    """
    Host-side emotion detector manager.
    Communicates with persistent emotion_worker.py via line-buffered stdin/stdout IPC.
    Guarantees no TensorFlow/DeepFace code is imported or executed on the host process.
    """

    def __init__(
        self,
        detector_backend: str = "opencv",
        timeout_seconds: float = 4.0,
        temp_frame_path: str = "assets/temp_frame.jpg"
    ) -> None:
        self.detector_backend = detector_backend
        self.timeout_seconds = timeout_seconds
        self.temp_frame_path = os.path.abspath(temp_frame_path)
        os.makedirs(os.path.dirname(self.temp_frame_path), exist_ok=True)

        self.worker_script = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "emotion_worker.py")
        )
        self.python_bin = sys.executable

        self.worker_proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()

        # Telemetry metrics & exponential backoff state
        self.total_requests = 0
        self.successful_requests = 0
        self.worker_crashes = 0
        self.worker_recoveries = 0
        self._consecutive_failures = 0
        self._backoff_base_seconds = 0.25
        self._backoff_max_seconds = 2.0

        # Start persistent worker and register clean shutdown
        self._ensure_worker_alive()
        atexit.register(self.cleanup)

    def _ensure_worker_alive(self) -> bool:
        """Verifies that the persistent worker process is running, or launches a new one."""
        if self.worker_proc is not None and self.worker_proc.poll() is None:
            return True

        was_previously_running = (self.worker_proc is not None)
        if was_previously_running:
            self.worker_crashes += 1
            delay = min(self._backoff_base_seconds * (2 ** max(self._consecutive_failures - 1, 0)), self._backoff_max_seconds)
            if self._consecutive_failures > 0:
                print(
                    f"[WARNING emotion_detector] Detected crashed/terminated worker (exitcode={self.worker_proc.poll()}). "
                    f"Backing off {delay:.2f}s before restart (attempt {self._consecutive_failures})...",
                    file=sys.stderr,
                    flush=True
                )
                time.sleep(delay)
            else:
                print(f"[WARNING emotion_detector] Detected crashed/terminated worker (exitcode={self.worker_proc.poll()}). Restarting...", file=sys.stderr)

        self._terminate_worker()

        try:
            print("[INFO emotion_detector] Spawning persistent emotion_worker subprocess...", file=sys.stderr)
            t0 = time.perf_counter()
            worker_env = os.environ.copy()
            worker_env["DEEPFACE_DETECTOR_BACKEND"] = str(self.detector_backend or "opencv")
            self.worker_proc = subprocess.Popen(
                [self.python_bin, self.worker_script],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=sys.stderr,
                env=worker_env,
                text=True,
                bufsize=1
            )

            # Perform handshake check with PING
            self.worker_proc.stdin.write("PING\n")
            self.worker_proc.stdin.flush()

            # Wait for pong response with timeout
            rlist, _, _ = select.select([self.worker_proc.stdout], [], [], 15.0)
            if rlist:
                ping_line = self.worker_proc.stdout.readline()
                if ping_line:
                    ping_data = json.loads(ping_line.strip())
                    if ping_data.get("status") == "pong":
                        spawn_dur = time.perf_counter() - t0
                        if was_previously_running:
                            self.worker_recoveries += 1
                            print(f"[INFO emotion_detector] Persistent worker recovered in {spawn_dur:.2f}s", file=sys.stderr)
                        else:
                            print(f"[INFO emotion_detector] Persistent worker ready in {spawn_dur:.2f}s", file=sys.stderr)
                        return True

            print("[ERROR emotion_detector] Worker handshake failed or timed out.", file=sys.stderr)
            self._terminate_worker()
            return False

        except Exception as exc:
            print(f"[ERROR emotion_detector] Failed to spawn emotion_worker: {exc}", file=sys.stderr)
            self._terminate_worker()
            return False

    @property
    def worker_pid(self) -> Optional[int]:
        """Returns the PID of the active worker process, or None if not running."""
        if self.worker_proc is not None and self.worker_proc.poll() is None:
            return self.worker_proc.pid
        return None

    def _send_ipc_request(self, img_path: str, timeout: float) -> Optional[Dict[str, Any]]:
        """Sends an image path to the worker via stdin and awaits JSON on stdout with timeout."""
        if self.worker_proc is None or self.worker_proc.poll() is not None:
            return None

        pid = self.worker_proc.pid
        t0 = time.perf_counter()
        try:
            print(f"[WORKER] request sent | pid={pid}, path={img_path}", file=sys.stderr, flush=True)
            self.worker_proc.stdin.write(img_path + "\n")
            self.worker_proc.stdin.flush()

            rlist, _, _ = select.select([self.worker_proc.stdout], [], [], timeout)
            if not rlist:
                print(f"[WARNING emotion_detector] IPC read timed out after {timeout}s", file=sys.stderr, flush=True)
                return None

            raw_line = self.worker_proc.stdout.readline()
            if not raw_line or not raw_line.strip():
                print("[WARNING emotion_detector] Worker stdout returned EOF or empty line", file=sys.stderr, flush=True)
                return None

            data = json.loads(raw_line.strip())
            dur = time.perf_counter() - t0
            print(f"[WORKER] response received | pid={pid}, success={data.get('success', False)}, duration={dur:.3f}s", file=sys.stderr, flush=True)
            return data

        except Exception as exc:
            print(f"[WARNING emotion_detector] Exception during IPC transaction: {exc}", file=sys.stderr, flush=True)
            return None

    def _atomic_fallback(self, img_path: str) -> Optional[Dict[str, Any]]:
        """Executes a one-off atomic subprocess call with strict timeout as the ultimate safety net."""
        try:
            print("[INFO emotion_detector] Executing atomic subprocess fallback...", file=sys.stderr, flush=True)
            res = subprocess.run(
                [self.python_bin, self.worker_script, img_path],
                capture_output=True,
                text=True,
                timeout=12.0
            )
            if res.returncode == 0 and res.stdout.strip():
                return json.loads(res.stdout.strip())
            print(f"[ERROR emotion_detector] Atomic fallback failed (code {res.returncode}): {res.stderr}", file=sys.stderr, flush=True)
        except Exception as exc:
            print(f"[ERROR emotion_detector] Atomic fallback exception: {exc}", file=sys.stderr, flush=True)
        return None

    def detect_emotion(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Analyzes a single camera frame for facial emotions via isolated worker IPC.
        Thread-safe, non-blocking to other system threads, with automated self-healing.
        """
        self.total_requests += 1

        if frame is None or getattr(frame, "size", 0) == 0:
            return self._build_failure_response("Empty or invalid frame.")

        frame_shape = getattr(frame, "shape", None)
        frame_dtype = getattr(frame, "dtype", None)
        print(f"[EMOTION_DETECTOR] detect_emotion called | frame_shape={frame_shape}, dtype={frame_dtype}", file=sys.stderr, flush=True)

        with self._lock:
            try:
                # Save frame temporarily for worker analysis and verify write
                write_ok = cv2.imwrite(self.temp_frame_path, frame)
                if not write_ok:
                    err = f"cv2.imwrite failed to write frame to {self.temp_frame_path}"
                    print(f"[ERROR emotion_detector] {err}", file=sys.stderr, flush=True)
                    return self._build_failure_response(err)
                size_bytes = os.path.getsize(self.temp_frame_path) if os.path.exists(self.temp_frame_path) else 0
                print(f"[EMOTION_DETECTOR] temp frame written | path={self.temp_frame_path}, size={size_bytes}B", file=sys.stderr, flush=True)
            except Exception as exc:
                return self._build_failure_response(f"Failed to write temporary frame: {exc}")

            # Primary Attempt: Persistent Worker IPC
            data = None
            if self._ensure_worker_alive():
                data = self._send_ipc_request(self.temp_frame_path, timeout=self.timeout_seconds)

            # Self-Healing Recovery Attempt: If worker hung or crashed (with exponential backoff)
            if data is None:
                self.worker_crashes += 1
                self._consecutive_failures += 1
                delay = min(self._backoff_base_seconds * (2 ** (self._consecutive_failures - 1)), self._backoff_max_seconds)
                print(
                    f"[WARNING emotion_detector] Worker failed. Attempting self-healing restart after {delay:.2f}s backoff...",
                    file=sys.stderr,
                    flush=True
                )
                self._terminate_worker()
                time.sleep(delay)

                if self._ensure_worker_alive():
                    self.worker_recoveries += 1
                    print("[INFO emotion_detector] Worker recovered. Retrying inference...", file=sys.stderr, flush=True)
                    data = self._send_ipc_request(self.temp_frame_path, timeout=self.timeout_seconds)

            # Ultimate Safety Fallback: Atomic Subprocess Run
            if data is None:
                print("[WARNING emotion_detector] Persistent worker recovery failed. Falling back to atomic execution.", file=sys.stderr, flush=True)
                data = self._atomic_fallback(self.temp_frame_path)

            if data is None:
                return self._build_failure_response("All inference attempts (persistent IPC and atomic fallback) failed.")

            if not data.get("success", False):
                return self._build_failure_response(data.get("error_message") or data.get("error") or "Unknown worker error")

            # Parse and normalize successful response
            self._consecutive_failures = 0
            self.successful_requests += 1
            return self._normalize_success_response(data)

    def _normalize_success_response(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Normalizes worker JSON response into a consistent schema for Streamlit & Aggregator."""
        raw_emotion = str(data.get("dominant_emotion") or data.get("emotion") or "Neutral").lower()
        dominant_emotion = EMOTION_KEYS.get(raw_emotion, raw_emotion.capitalize())

        raw_scores = data.get("emotion_scores") or data.get("emotions") or {}
        emotion_scores: Dict[str, float] = {}
        for k, v in raw_scores.items():
            fmt_key = EMOTION_KEYS.get(str(k).lower(), str(k).capitalize())
            emotion_scores[fmt_key] = round(float(v), 1)

        for cap_key in EMOTION_KEYS.values():
            if cap_key not in emotion_scores:
                emotion_scores[cap_key] = 0.0

        confidence = float(data.get("confidence", emotion_scores.get(dominant_emotion, 0.0)))
        region = data.get("region", {"x": 0, "y": 0, "w": 0, "h": 0})

        return {
            "success": True,
            "emotion": dominant_emotion,
            "dominant_emotion": dominant_emotion,
            "confidence": confidence,
            "emotions": emotion_scores,
            "emotion_scores": emotion_scores,
            "region": region,
            "inference_time_ms": data.get("inference_time_ms", 0.0),
            "error": None,
            "error_message": None
        }

    def _build_failure_response(self, error_message: str) -> Dict[str, Any]:
        """Constructs a deterministic failure response matching the system schema."""
        empty_scores = {k: 0.0 for k in EMOTION_KEYS.values()}
        return {
            "success": False,
            "emotion": "",
            "dominant_emotion": "",
            "confidence": 0.0,
            "emotions": empty_scores,
            "emotion_scores": empty_scores,
            "region": {"x": 0, "y": 0, "w": 0, "h": 0},
            "inference_time_ms": 0.0,
            "error": error_message,
            "error_message": error_message
        }

    def draw_emotion_overlay(self, frame: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
        """
        Renders bounding box and prediction label onto the image frame.
        Draws green rectangle and filled text badge above detected face.
        """
        if not result or not result.get("success", False):
            return frame

        annotated = frame.copy()
        region = result.get("region", {})
        x = int(region.get("x", 0))
        y = int(region.get("y", 0))
        w = int(region.get("w", 0))
        h = int(region.get("h", 0))

        dominant_emotion = result.get("dominant_emotion", "")
        confidence = result.get("confidence", 0.0)

        if w > 0 and h > 0:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
            label_str = f"{dominant_emotion} ({confidence:.1f}%)"
            (tw, th), _ = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(
                annotated,
                (x, max(0, y - th - 10)),
                (x + tw + 10, y),
                (0, 255, 0),
                cv2.FILLED
            )
            cv2.putText(
                annotated,
                label_str,
                (x + 5, max(0, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 0),
                2
            )

        return annotated

    def _terminate_worker(self) -> None:
        """Terminates the persistent worker process cleanly."""
        if self.worker_proc is None:
            return

        proc = self.worker_proc
        self.worker_proc = None

        try:
            if proc.poll() is None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    proc.wait(timeout=1.5)
                except Exception:
                    pass

            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    pass

            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=1.0)

        except Exception as exc:
            print(f"[WARNING emotion_detector] Error terminating worker: {exc}", file=sys.stderr)
        finally:
            try:
                if proc.stdin:
                    proc.stdin.close()
                if proc.stdout:
                    proc.stdout.close()
            except Exception:
                pass

    def cleanup(self) -> None:
        """Public cleanup hook called at application termination."""
        with self._lock:
            self._terminate_worker()

    def __del__(self) -> None:
        self.cleanup()
