"""
Mocked End-to-End Pipeline Integration Test.
Implements the full lifecycle test specified in Section 14:
Webcam / Frame Stream -> Emotion Detector -> Mood Stability State Machine ->
Gemini Recommendation -> YouTube Verification -> 5 Songs Display.

Verifies:
1. Initial: recommendation_generation_count = 1 (after 25s)
2. After random fluctuations: recommendation_generation_count = 1
3. After a different emotion becomes stable for 20 sec: recommendation_generation_count = 2
4. After another temporary fluctuation: recommendation_generation_count = 2
5. After another stable 20-sec mood change: recommendation_generation_count = 3
"""

import unittest
from unittest.mock import patch, MagicMock

import numpy as np
from mood_state_machine import MoodStateMachine, MoodState
from music_player import MusicPlayer
from ai_recommender import AIRecommenderEngine


class TestMoodPipelineIntegration(unittest.TestCase):

    def setUp(self):
        self.music_player = MusicPlayer()
        self.recommender = AIRecommenderEngine(music_player=self.music_player)
        self.msm = MoodStateMachine(
            initial_window_seconds=25.0,
            stability_threshold_seconds=20.0,
            min_confidence=30.0
        )
        self.displayed_recommendations = []
        self.rec_generation_count = 0

    def _simulate_recommendation_generation(self, trigger):
        """Simulates recommendation generation for a triggered state machine event."""
        self.rec_generation_count += 1
        emotion = trigger["emotion"]
        confidence = trigger["confidence"]
        reason = trigger["reason"]

        rec_data = self.recommender.recommend(
            dominant_emotion=emotion,
            confidence=confidence,
            language="English",
            genre="Pop"
        )
        tracks = rec_data.get("tracks", [])
        self.assertEqual(len(tracks), 5, "Must generate exactly 5 songs")
        for t in tracks:
            self.assertTrue(t.get("verified"))
            self.assertTrue(t.get("youtube_video_id"))

        self.displayed_recommendations = tracks
        return rec_data

    def test_full_pipeline_lifecycle(self):
        """Executes the complete mocked E2E pipeline lifecycle."""
        t0 = 1000.0

        print("\n" + "=" * 65)
        print("STAGE 1: 25-Second Initial Emotion Analysis")
        print("=" * 65)

        # 1. First 25 seconds: user is predominantly Happy
        for i in range(25):
            t = t0 + i
            # Mostly Happy (85%) with occasional Neutral jitter
            frame_emotion = "Neutral" if i in (5, 12) else "Happy"
            conf = 88.0 if frame_emotion == "Happy" else 75.0
            triggered = self.msm.add_detection(frame_emotion, conf, t)
            self.assertFalse(triggered)

        # At t=25.0, 25 seconds complete
        t_init = t0 + 25.0
        triggered = self.msm.add_detection("Happy", 90.0, t_init)
        self.assertTrue(triggered, "Initial 25-second window must trigger recommendation")

        trigger = self.msm.consume_recommendation_trigger()
        self.assertIsNotNone(trigger)
        self.assertEqual(trigger["emotion"], "Happy")
        self.assertEqual(trigger["reason"], "initial_25_second_analysis")

        self._simulate_recommendation_generation(trigger)
        self.assertEqual(self.rec_generation_count, 1)
        initial_songs = [t["title"] for t in self.displayed_recommendations]
        print(f"-> Initial Recommendation #1: Dominant Emotion = Happy | 5 Songs: {initial_songs}")

        print("\n" + "=" * 65)
        print("STAGE 2: Continuous Monitoring with Normal Fluctuations")
        print("=" * 65)

        # Simulate 40 seconds of random fluctuations (Sad for 4s, Neutral for 8s, Angry for 3s, Happy for 10s)
        # None of these remain stable for 20s
        jitter_sequence = (
            [("Sad", 4)] +
            [("Neutral", 8)] +
            [("Angry", 3)] +
            [("Sad", 6)] +
            [("Happy", 10)] +
            [("Surprise", 5)] +
            [("Happy", 4)]
        )
        t_cur = t_init + 1.0
        for emo, duration in jitter_sequence:
            for _ in range(duration):
                triggered = self.msm.add_detection(emo, 82.0, t_cur)
                self.assertFalse(triggered, f"Jitter emotion {emo} must not trigger recommendation")
                t_cur += 1.0

        # Verify recommendations did NOT change
        self.assertEqual(self.rec_generation_count, 1, "Must remain 1 after normal fluctuations")
        current_songs = [t["title"] for t in self.displayed_recommendations]
        self.assertEqual(current_songs, initial_songs)
        print("-> Confirmed: recommendation_generation_count remains 1 after 40s of fluctuations")

        print("\n" + "=" * 65)
        print("STAGE 3: 20-Second Continuous Stable Mood Change (Happy -> Sad)")
        print("=" * 65)

        # User becomes Sad and remains stable for 20 seconds (t_start to t_start + 20s)
        for i in range(1, 22):
            t = t_cur + i
            triggered = self.msm.add_detection("Sad", 86.0, t)
            if i < 21:
                self.assertFalse(triggered, f"Premature trigger at stability second {i}/20")
            else:
                self.assertTrue(triggered, "Must trigger at exactly 20 seconds of continuous stability")

        trigger = self.msm.consume_recommendation_trigger()
        self.assertIsNotNone(trigger)
        self.assertEqual(trigger["emotion"], "Sad")
        self.assertEqual(trigger["previous_emotion"], "Happy")
        self.assertEqual(trigger["reason"], "20_second_stable_mood_change")

        self._simulate_recommendation_generation(trigger)
        self.assertEqual(self.rec_generation_count, 2, "Must be 2 after 20s stable mood change")
        sad_songs = [t["title"] for t in self.displayed_recommendations]
        print(f"-> Recommendation #2: Dominant Emotion = Sad | 5 Songs: {sad_songs}")

        print("\n" + "=" * 65)
        print("STAGE 4: Another Temporary Fluctuation (Sad -> Happy 8s -> Sad)")
        print("=" * 65)

        t_cur = t_cur + 22.0
        # Happy for 8 seconds, then back to Sad
        for _ in range(8):
            self.assertFalse(self.msm.add_detection("Happy", 85.0, t_cur))
            t_cur += 1.0

        # Back to Sad (reverts)
        for _ in range(5):
            self.assertFalse(self.msm.add_detection("Sad", 85.0, t_cur))
            t_cur += 1.0

        self.assertEqual(self.rec_generation_count, 2, "Must remain 2 after temporary fluctuation")
        print("-> Confirmed: recommendation_generation_count remains 2 after fluctuation")

        print("\n" + "=" * 65)
        print("STAGE 5: Another Stable 20-Sec Mood Change (Sad -> Angry)")
        print("=" * 65)

        # User becomes Angry and remains stable for 20 seconds
        for i in range(1, 22):
            t = t_cur + i
            triggered = self.msm.add_detection("Angry", 88.0, t)
            if i < 21:
                self.assertFalse(triggered)
            else:
                self.assertTrue(triggered)

        trigger = self.msm.consume_recommendation_trigger()
        self.assertIsNotNone(trigger)
        self.assertEqual(trigger["emotion"], "Angry")
        self.assertEqual(trigger["previous_emotion"], "Sad")

        self._simulate_recommendation_generation(trigger)
        self.assertEqual(self.rec_generation_count, 3, "Must be 3 after second stable mood change")
        angry_songs = [t["title"] for t in self.displayed_recommendations]
        print(f"-> Recommendation #3: Dominant Emotion = Angry | 5 Songs: {angry_songs}")

        # Check telemetry timeline
        timeline = self.msm.get_timeline()
        self.assertEqual(len(timeline), 3)
        self.assertEqual(timeline[0]["reason"], "initial_25_second_analysis")
        self.assertEqual(timeline[1]["reason"], "20_second_stable_mood_change")
        self.assertEqual(timeline[2]["reason"], "20_second_stable_mood_change")

        print("\n" + "=" * 65)
        print("MOCKED E2E INTEGRATION TEST COMPLETED SUCCESSFULLY!")
        print("=" * 65)


if __name__ == "__main__":
    unittest.main(verbosity=2)
