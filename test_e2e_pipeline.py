"""
End-to-End Pipeline Integration Test.
Verifies the complete dataflow:
Subprocess Emotion Detection -> Emotion Aggregator -> AI Recommender -> Music Player Metadata
"""

import os
import sys
import time
import json
import cv2
import numpy as np

from emotion_detector import DeepFaceEmotionDetector
from music_player import MusicPlayer
from ai_recommender import AIRecommenderEngine


def test_e2e():
    print("=" * 65)
    print("END-TO-END PIPELINE INTEGRATION TEST")
    print("=" * 65)

    # 1. Initialize detector
    print("\n[STEP 1] Starting Subprocess Emotion Detector...")
    detector = DeepFaceEmotionDetector(detector_backend="opencv")
    frame = cv2.imread("assets/temp_frame.jpg")
    if frame is None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # 2. Run emotion detection
    print("\n[STEP 2] Running isolated inference...")
    res = detector.detect_emotion(frame)
    print(f"-> Detection result: Success={res['success']}, Emotion={res['dominant_emotion']}, Conf={res['confidence']}%")
    assert res["success"] is True

    # 3. Simulate Aggregation
    dominant_emotion = res["dominant_emotion"]
    confidence = res["confidence"]

    # 4. Initialize MusicPlayer and AI Recommender
    print("\n[STEP 3] Initializing MusicPlayer & AIRecommenderEngine...")
    music_player = MusicPlayer()
    recommender = AIRecommenderEngine(music_player=music_player)

    # 5. Generate Recommendations (testing fallback / API)
    print(f"\n[STEP 4] Requesting recommendations for emotion: {dominant_emotion}...")
    rec_result = recommender.recommend(
        dominant_emotion=dominant_emotion,
        confidence=confidence,
        language="English",
        genre="Pop"
    )

    print(f"-> Source: {rec_result.get('source')}")
    print(f"-> Mood Summary: {rec_result.get('mood_summary')}")
    print(f"-> Recommended Songs ({len(rec_result.get('songs', []))}):")
    for s in rec_result.get("songs", []):
        print(f"    * {s.get('title')} by {s.get('artist')}")

    print(f"-> Verified YouTube Tracks ({len(rec_result.get('tracks', []))}):")
    for t in rec_result.get("tracks", []):
        assert t.get("verified") is True, f"Unverified track: {t}"
        assert t.get("youtube_video_id"), f"Missing YouTube Video ID: {t}"
        print(f"    ▶️ [ID: {t.get('youtube_video_id')}] {t.get('title')} by {t.get('artist')} (URL: {t.get('youtube_url')})")

    assert len(rec_result.get("tracks", [])) > 0, "No verified YouTube tracks returned!"

    # Clean up detector
    detector.cleanup()
    print("\n" + "=" * 65)
    print("E2E INTEGRATION TEST PASSED SUCCESSFULLY!")
    print("=" * 65)


if __name__ == "__main__":
    test_e2e()
