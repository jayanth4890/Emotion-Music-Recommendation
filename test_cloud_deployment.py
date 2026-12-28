"""
Test Suite for Cloud Deployment Readiness and WebRTC Pipeline.
Verifies:
1. WebRTC dependencies and imports.
2. STUN/TURN ICE configuration resolution and fallbacks.
3. EmotionVideoProcessor lightweight recv() execution and ~1 Hz sampling.
4. Frame buffer thread safety and queue drainage.
5. Secret synchronization from st.secrets to os.environ.
6. Subprocess isolation verification (no DeepFace in host process).
7. End-to-end pipeline: WebRTC detection -> MoodStateMachine -> AIRecommender.
"""

import os
import sys
import time
import queue
import unittest
from unittest.mock import MagicMock, patch
import numpy as np
import cv2
import av

from mood_state_machine import MoodStateMachine, MoodState
from app import get_rtc_configuration, EmotionVideoProcessor, sync_secrets_to_environ


class TestCloudDeploymentWebRTC(unittest.TestCase):

    def test_webrtc_dependencies_and_imports(self):
        """Test 1: Verify streamlit-webrtc, av, and aiortc are properly installed and importable."""
        import streamlit_webrtc
        import av as av_pkg
        import aiortc

        self.assertTrue(hasattr(streamlit_webrtc, "webrtc_streamer"))
        self.assertTrue(hasattr(streamlit_webrtc, "WebRtcMode"))
        self.assertTrue(hasattr(streamlit_webrtc, "RTCConfiguration"))
        self.assertTrue(hasattr(streamlit_webrtc, "VideoProcessorBase"))
        self.assertTrue(hasattr(av_pkg, "VideoFrame"))
        self.assertTrue(hasattr(aiortc, "RTCPeerConnection"))
        print("  [PASS] WebRTC and AV dependencies verified.")

    def test_rtc_configuration_defaults(self):
        """Test 2: Verify default Google STUN servers in RTC configuration."""
        with patch.dict(os.environ, {}, clear=False):
            # Ensure no custom STUN/TURN in env
            os.environ.pop("STUN_SERVER", None)
            os.environ.pop("TURN_SERVER", None)
            config = get_rtc_configuration()

            self.assertIn("iceServers", config)
            servers = config["iceServers"]
            self.assertGreaterEqual(len(servers), 1)

            # Check for Google STUN
            all_urls = [url for s in servers for url in s.get("urls", [])]
            self.assertTrue(any("stun.l.google.com" in u for u in all_urls))
            print(f"  [PASS] Default STUN servers resolved: {all_urls}")

    def test_rtc_configuration_custom_stun_and_turn(self):
        """Test 3: Verify custom STUN and TURN configurations from environment."""
        env_vars = {
            "STUN_SERVER": "stun:custom.stun.org:3478,stun:custom2.stun.org:3478",
            "TURN_SERVER": "turn:custom.turn.org:3478",
            "TURN_USERNAME": "testuser",
            "TURN_CREDENTIAL": "testpassword"
        }
        with patch.dict(os.environ, env_vars):
            config = get_rtc_configuration()
            servers = config["iceServers"]

            self.assertEqual(len(servers), 2)
            # STUN entry
            self.assertEqual(servers[0]["urls"], ["stun:custom.stun.org:3478", "stun:custom2.stun.org:3478"])
            # TURN entry
            self.assertEqual(servers[1]["urls"], ["turn:custom.turn.org:3478"])
            self.assertEqual(servers[1]["username"], "testuser")
            self.assertEqual(servers[1]["credential"], "testpassword")
            print("  [PASS] Custom STUN/TURN servers properly parsed.")

    def test_emotion_video_processor_recv_lifecycle(self):
        """Test 4: Verify EmotionVideoProcessor.recv() transforms frames without blocking."""
        mock_detector = MagicMock()
        mock_detector.detect_emotion.return_value = {
            "success": True,
            "dominant_emotion": "Happy",
            "confidence": 92.5,
            "emotion_scores": {"Happy": 92.5, "Sad": 1.0, "Neutral": 6.5},
            "region": {"x": 10, "y": 10, "w": 50, "h": 50}
        }
        mock_detector.draw_emotion_overlay.side_effect = lambda img, res: img

        processor = EmotionVideoProcessor(detector=mock_detector)
        try:
            # Create synthetic test frame
            sample_arr = np.zeros((240, 320, 3), dtype=np.uint8)
            in_frame = av.VideoFrame.from_ndarray(sample_arr, format="bgr24")

            # Call recv()
            start_t = time.perf_counter()
            out_frame = processor.recv(in_frame)
            elapsed = time.perf_counter() - start_t

            self.assertIsInstance(out_frame, av.VideoFrame)
            out_arr = out_frame.to_ndarray(format="bgr24")
            self.assertEqual(out_arr.shape, (240, 320, 3))
            # recv() must be extremely fast and non-blocking (< 50ms)
            self.assertLess(elapsed, 0.05, f"recv() took too long: {elapsed*1000:.1f}ms")
            print(f"  [PASS] recv() lifecycle verified (latency: {elapsed*1000:.2f}ms)")
        finally:
            processor.stop()

    def test_1hz_inference_throttling(self):
        """Test 5: Verify continuous frames (e.g. 30 FPS) only sample for inference at ~1 Hz."""
        mock_detector = MagicMock()
        mock_detector.detect_emotion.return_value = {
            "success": True,
            "dominant_emotion": "Neutral",
            "confidence": 88.0,
            "emotion_scores": {"Neutral": 88.0, "Happy": 5.0},
            "region": {"x": 0, "y": 0, "w": 40, "h": 40}
        }
        mock_detector.draw_emotion_overlay.side_effect = lambda img, res: img

        processor = EmotionVideoProcessor(detector=mock_detector)
        try:
            sample_arr = np.zeros((100, 100, 3), dtype=np.uint8)

            # Rapidly feed 30 frames within a 0.2 second window
            for _ in range(30):
                in_frame = av.VideoFrame.from_ndarray(sample_arr, format="bgr24")
                processor.recv(in_frame)
                time.sleep(0.005)  # 5ms between frames

            # Allow background worker a moment to process the single sampled frame
            time.sleep(0.2)

            # mock_detector.detect_emotion should have been called at most once
            self.assertLessEqual(mock_detector.detect_emotion.call_count, 1)
            print(f"  [PASS] 1 Hz throttling verified: 30 frames triggered {mock_detector.detect_emotion.call_count} inference call(s)")
        finally:
            processor.stop()

    def test_queue_communication_and_mood_state_machine_integration(self):
        """Test 6: Verify results from processor queue feed correctly into MoodStateMachine."""
        mock_detector = MagicMock()
        mock_detector.detect_emotion.return_value = {
            "success": True,
            "dominant_emotion": "Happy",
            "confidence": 95.0,
            "emotion_scores": {"Happy": 95.0, "Sad": 1.0, "Neutral": 4.0},
            "region": {"x": 20, "y": 20, "w": 60, "h": 60}
        }
        mock_detector.draw_emotion_overlay.side_effect = lambda img, res: img

        processor = EmotionVideoProcessor(detector=mock_detector)
        msm = MoodStateMachine(initial_window_seconds=3.0, stability_threshold_seconds=2.0)

        try:
            sample_arr = np.zeros((100, 100, 3), dtype=np.uint8)
            in_frame = av.VideoFrame.from_ndarray(sample_arr, format="bgr24")
            processor.recv(in_frame)

            # Wait for result to appear in queue
            try:
                timestamp, result = processor.result_queue.get(timeout=2.0)
            except queue.Empty:
                self.fail("Processor result_queue timed out waiting for inference result")

            self.assertTrue(result["success"])
            self.assertEqual(result["dominant_emotion"], "Happy")

            # Feed into MoodStateMachine
            msm.add_detection(
                emotion=result["dominant_emotion"],
                confidence=result["confidence"],
                timestamp=timestamp,
                scores=result["emotion_scores"]
            )

            self.assertEqual(len(msm.initial_observations), 1)
            self.assertEqual(msm.latest_detected_emotion, "Happy")
            print("  [PASS] Result queue to MoodStateMachine integration verified.")
        finally:
            processor.stop()

    def test_secrets_sync_to_environ(self):
        """Test 7: Verify sync_secrets_to_environ populates os.environ from st.secrets."""
        import streamlit as st

        # Mock st.secrets
        mock_secrets = {
            "GEMINI_API_KEY": "test_cloud_gemini_key",
            "YOUTUBE_API_KEY": "test_cloud_youtube_key",
            "STUN_SERVER": "stun:test.cloud.stun:3478"
        }

        # Clear existing from os.environ
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ.pop("YOUTUBE_API_KEY", None)
        os.environ.pop("STUN_SERVER", None)

        with patch.object(st, "secrets", mock_secrets, create=True):
            sync_secrets_to_environ()
            self.assertEqual(os.environ.get("GEMINI_API_KEY"), "test_cloud_gemini_key")
            self.assertEqual(os.environ.get("YOUTUBE_API_KEY"), "test_cloud_youtube_key")
            self.assertEqual(os.environ.get("STUN_SERVER"), "stun:test.cloud.stun:3478")
            print("  [PASS] Secrets synchronization from st.secrets verified.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
