"""
Isolated Subprocess Worker for DeepFace Emotion Recognition.
Runs in a separate OS process to completely eliminate TensorFlow C++ mutex deadlocks.
Communicates strictly via JSON over stdin/stdout IPC.
All logging, diagnostics, and TensorFlow output are diverted to stderr.
"""

import os
import sys

# STEP 3: Configure environment variables BEFORE importing DeepFace/TensorFlow
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import json
import time
from typing import Any, Dict

# Preserve real stdout for IPC before redirecting default sys.stdout
_IPC_STDOUT = sys.stdout
# Redirect sys.stdout to sys.stderr so no library can accidentally print to IPC channel
sys.stdout = sys.stderr

import shutil
import cv2
from deepface import DeepFace

EMOTION_KEYS: Dict[str, str] = {
    "happy": "Happy",
    "sad": "Sad",
    "angry": "Angry",
    "fear": "Fear",
    "surprise": "Surprise",
    "neutral": "Neutral",
    "disgust": "Disgust"
}

_LOGGED_FIRST_DEEPFACE = False


def ensure_local_assets() -> None:
    """Ensures YuNet weights and Haar cascades are available locally."""
    try:
        # 1. Preload YuNet weights into ~/.deepface/weights/
        deepface_home = os.path.expanduser("~/.deepface/weights")
        os.makedirs(deepface_home, exist_ok=True)
        target_path = os.path.join(deepface_home, "face_detection_yunet_2023mar.onnx")
        local_asset = os.path.abspath(os.path.join(os.path.dirname(__file__), "assets", "weights", "face_detection_yunet_2023mar.onnx"))
        if not os.path.exists(target_path) and os.path.exists(local_asset):
            shutil.copyfile(local_asset, target_path)
            print("[INFO emotion_worker] Preloaded local YuNet weights to ~/.deepface/weights/", file=sys.stderr, flush=True)

        # 2. Preload Haar cascades into cv2/data/ if CascadeClassifier is supported
        if hasattr(cv2, "CascadeClassifier"):
            data_dir = os.path.join(os.path.dirname(cv2.__file__), "data")
            os.makedirs(data_dir, exist_ok=True)
            for fname in ["haarcascade_frontalface_default.xml", "haarcascade_eye.xml"]:
                target_f = os.path.join(data_dir, fname)
                local_f = os.path.abspath(os.path.join(os.path.dirname(__file__), "assets", "haarcascades", fname))
                if not os.path.exists(target_f) and os.path.exists(local_f):
                    shutil.copyfile(local_f, target_f)
    except Exception as exc:
        print(f"[DEBUG emotion_worker] Asset preloading notice: {exc}", file=sys.stderr, flush=True)


ensure_local_assets()


def send_ipc_response(data: Dict[str, Any]) -> None:
    """Writes a single JSON response followed by newline to IPC stdout and flushes."""
    try:
        payload = json.dumps(data)
        _IPC_STDOUT.write(payload + "\n")
        _IPC_STDOUT.flush()
    except Exception as exc:
        print(f"[ERROR emotion_worker] Failed to write IPC response: {exc}", file=sys.stderr, flush=True)


def analyze_image(img_path: str) -> None:
    """Analyzes an image file for facial emotions using DeepFace."""
    global _LOGGED_FIRST_DEEPFACE
    if not img_path or not os.path.exists(img_path):
        send_ipc_response({
            "success": False,
            "emotion": "",
            "dominant_emotion": "",
            "confidence": 0.0,
            "emotions": {},
            "emotion_scores": {},
            "region": {"x": 0, "y": 0, "w": 0, "h": 0},
            "error": f"Image path does not exist: {img_path}",
            "error_message": f"Image path does not exist: {img_path}"
        })
        return

    try:
        start_t = time.perf_counter()
        # Honor requested backend from host env (with OpenCV 5.0+ compatibility guard).
        # In OpenCV 5.0+, CascadeClassifier was removed and replaced by native FaceDetectorYN ('yunet').
        requested_backend = os.getenv("DEEPFACE_DETECTOR_BACKEND", "opencv").strip().lower() or "opencv"
        if requested_backend == "opencv" and not hasattr(cv2, "CascadeClassifier"):
            backend = "yunet"
        else:
            backend = requested_backend
        try:
            results = DeepFace.analyze(
                img_path=img_path,
                actions=["emotion"],
                enforce_detection=False,
                detector_backend=backend,
                silent=True
            )
        except Exception as det_exc:
            print(f"[WARNING emotion_worker] Primary detector {backend} failed: {det_exc}. Falling back to 'skip'...", file=sys.stderr, flush=True)
            results = DeepFace.analyze(
                img_path=img_path,
                actions=["emotion"],
                enforce_detection=False,
                detector_backend="skip",
                silent=True
            )
        duration = time.perf_counter() - start_t
        if not _LOGGED_FIRST_DEEPFACE:
            _LOGGED_FIRST_DEEPFACE = True
            print(f"[{time.strftime('%H:%M:%S')}] [DEEPFACE] inference completed | duration={duration:.3f}s, backend={backend}", file=sys.stderr, flush=True)
        else:
            print(f"[DEBUG emotion_worker] DeepFace ({backend}) inference completed in {duration:.3f}s", file=sys.stderr, flush=True)

        if isinstance(results, list) and len(results) > 0:
            res = results[0]
        elif isinstance(results, dict):
            res = results
        else:
            send_ipc_response({
                "success": False,
                "emotion": "",
                "dominant_emotion": "",
                "confidence": 0.0,
                "emotions": {},
                "emotion_scores": {},
                "region": {"x": 0, "y": 0, "w": 0, "h": 0},
                "error": "No face detected in image",
                "error_message": "No face detected in image"
            })
            return

        raw_emo = str(res.get("dominant_emotion", "neutral")).lower()
        dominant_cap = EMOTION_KEYS.get(raw_emo, raw_emo.capitalize())

        raw_scores = res.get("emotion", {})
        emotions_cap = {}
        for k, v in raw_scores.items():
            cap_key = EMOTION_KEYS.get(str(k).lower(), str(k).capitalize())
            emotions_cap[cap_key] = round(float(v), 1)

        for k_cap in EMOTION_KEYS.values():
            if k_cap not in emotions_cap:
                emotions_cap[k_cap] = 0.0

        confidence = float(emotions_cap.get(dominant_cap, 0.0))

        region = res.get("region", {})
        clean_region = {
            "x": int(region.get("x", 0)),
            "y": int(region.get("y", 0)),
            "w": int(region.get("w", 0)),
            "h": int(region.get("h", 0))
        }

        output = {
            "success": True,
            "emotion": dominant_cap,
            "dominant_emotion": dominant_cap,
            "confidence": confidence,
            "emotions": emotions_cap,
            "emotion_scores": emotions_cap,
            "region": clean_region,
            "inference_time_ms": round(duration * 1000, 1),
            "error": None,
            "error_message": None
        }
        send_ipc_response(output)

    except Exception as exc:
        print(f"[ERROR emotion_worker] Exception during inference: {exc}", file=sys.stderr, flush=True)
        send_ipc_response({
            "success": False,
            "emotion": "",
            "dominant_emotion": "",
            "confidence": 0.0,
            "emotions": {},
            "emotion_scores": {},
            "region": {"x": 0, "y": 0, "w": 0, "h": 0},
            "error": str(exc),
            "error_message": str(exc)
        })


def main():
    if len(sys.argv) >= 2:
        # Standalone / Fallback invocation mode
        analyze_image(sys.argv[1])
        return

    # Persistent daemon mode
    print("[INFO emotion_worker] Persistent worker started. Listening on stdin...", file=sys.stderr, flush=True)
    for line in sys.stdin:
        cmd = line.strip()
        if not cmd:
            continue
        if cmd == "QUIT":
            print("[INFO emotion_worker] Received QUIT command. Exiting.", file=sys.stderr, flush=True)
            break
        if cmd == "PING":
            send_ipc_response({"success": True, "status": "pong"})
            continue
        analyze_image(cmd)


if __name__ == "__main__":
    main()
