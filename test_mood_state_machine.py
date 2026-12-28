"""
Unit Test Suite for Mood Stability State Machine & Recommendation Pipeline.
Implements 18 deterministic unit tests specified in Section 13.
No real webcam or network access required.
"""

import copy
import json
import unittest
from unittest.mock import MagicMock, patch

from mood_state_machine import MoodStateMachine, MoodState, VALENCE_MAP
from youtube_service import YouTubeService, Track, CURATED_VERIFIED_YOUTUBE_CATALOG
from music_player import MusicPlayer
from ai_recommender import AIRecommenderEngine, LANGUAGE_MOOD_FALLBACK_CATALOG


class TestMoodStateMachine(unittest.TestCase):

    def setUp(self):
        self.msm = MoodStateMachine(
            initial_window_seconds=25.0,
            stability_threshold_seconds=20.0,
            min_confidence=30.0
        )

    # ------------------------------------------------------------------
    # TEST 1: Initial 25 Seconds
    # ------------------------------------------------------------------
    def test_01_initial_25_seconds(self):
        """Simulate emotion observations during the first 25 seconds.
        Initial analysis completes once, triggers one recommendation for dominant emotion."""
        t0 = 1000.0
        # Feed Happy for 20 frames at 1 frame per second
        for i in range(20):
            triggered = self.msm.add_detection("Happy", 85.0, t0 + i)
            self.assertFalse(triggered)
            self.assertEqual(self.msm.state, MoodState.INITIAL_ANALYSIS)

        # Feed Neutral for 4 frames
        for i in range(20, 24):
            triggered = self.msm.add_detection("Neutral", 70.0, t0 + i)
            self.assertFalse(triggered)

        # Frame 25 at t0 + 25.0 completes the window
        triggered = self.msm.add_detection("Happy", 88.0, t0 + 25.0)
        self.assertTrue(triggered)
        self.assertEqual(self.msm.state, MoodState.INITIAL_RECOMMENDATION)
        self.assertEqual(self.msm.current_recommendation_emotion, "Happy")
        self.assertEqual(self.msm.recommendation_count, 1)

        trigger = self.msm.consume_recommendation_trigger()
        self.assertIsNotNone(trigger)
        self.assertEqual(trigger["emotion"], "Happy")
        self.assertEqual(trigger["reason"], "initial_25_second_analysis")
        self.assertEqual(self.msm.state, MoodState.MONITORING)

    # ------------------------------------------------------------------
    # TEST 2: No Automatic 25-Second Regeneration
    # ------------------------------------------------------------------
    def test_02_no_automatic_25_second_regeneration(self):
        """After initial recommendation, simulate t=25, 50, 75, 100 sec.
        Recommendation generation count must remain 1 without a 20s stable mood change."""
        t0 = 1000.0
        # Initialize with Happy at 25s
        for i in range(26):
            self.msm.add_detection("Happy", 85.0, t0 + i)
        self.msm.consume_recommendation_trigger()
        self.assertEqual(self.msm.recommendation_count, 1)

        # Simulate 100 more seconds of Happy with occasional 2-3s fluctuations
        for i in range(26, 126):
            # Introduce brief 2s fluctuation at i=50,51 (not 20s stable)
            emotion = "Sad" if i in (50, 51) else "Happy"
            triggered = self.msm.add_detection(emotion, 80.0, t0 + i)
            self.assertFalse(triggered, f"False trigger at t={t0+i}")
            self.assertEqual(self.msm.recommendation_count, 1)

        self.assertEqual(self.msm.recommendation_count, 1)

    # ------------------------------------------------------------------
    # TEST 3: Temporary Emotion Change (5 seconds)
    # ------------------------------------------------------------------
    def test_03_temporary_emotion_change_5s(self):
        """Current Happy, simulate Sad for 5 seconds.
        No recommendation update; candidate=Sad; stability < 20s."""
        t0 = 1000.0
        for i in range(26):
            self.msm.add_detection("Happy", 85.0, t0 + i)
        self.msm.consume_recommendation_trigger()

        # Sad for 5 seconds (t=1026 to 1030)
        for i in range(1, 6):
            triggered = self.msm.add_detection("Sad", 80.0, t0 + 25.0 + i)
            self.assertFalse(triggered)

        self.assertEqual(self.msm.current_recommendation_emotion, "Happy")
        self.assertEqual(self.msm.candidate_emotion, "Sad")
        self.assertEqual(self.msm.recommendation_count, 1)
        ratio, cur_sec, target = self.msm.get_stability_progress(t0 + 30.0)
        self.assertEqual(cur_sec, 4)  # 1030 - 1026 = 4s
        self.assertLess(cur_sec, 20)

    # ------------------------------------------------------------------
    # TEST 4: 10-Second Change
    # ------------------------------------------------------------------
    def test_04_ten_second_change(self):
        """Sad remains for 10 seconds.
        No recommendation update; current recommendation remains Happy."""
        t0 = 1000.0
        for i in range(26):
            self.msm.add_detection("Happy", 85.0, t0 + i)
        self.msm.consume_recommendation_trigger()

        # Sad for 10 seconds
        for i in range(1, 11):
            triggered = self.msm.add_detection("Sad", 80.0, t0 + 25.0 + i)
            self.assertFalse(triggered)

        self.assertEqual(self.msm.current_recommendation_emotion, "Happy")
        self.assertEqual(self.msm.candidate_emotion, "Sad")
        self.assertEqual(self.msm.recommendation_count, 1)

    # ------------------------------------------------------------------
    # TEST 5: Exactly 20 Seconds
    # ------------------------------------------------------------------
    def test_05_exactly_20_seconds(self):
        """Sad remains continuously for 20 seconds.
        Recommendation updates exactly once, current recommendation becomes Sad,
        candidate timer resets."""
        t0 = 1000.0
        for i in range(26):
            self.msm.add_detection("Happy", 85.0, t0 + i)
        self.msm.consume_recommendation_trigger()

        # Sad starts at t=1026.0 (i=1) and reaches 20s at t=1046.0 (i=21)
        triggered_at_20 = False
        for i in range(1, 22):
            t = t0 + 25.0 + i
            triggered = self.msm.add_detection("Sad", 85.0, t)
            if i < 21:
                self.assertFalse(triggered, f"Triggered prematurely at i={i}, t={t}")
            else:
                triggered_at_20 = triggered

        self.assertTrue(triggered_at_20)
        self.assertEqual(self.msm.current_recommendation_emotion, "Sad")
        self.assertEqual(self.msm.previous_emotion, "Happy")
        self.assertIsNone(self.msm.candidate_emotion)
        self.assertEqual(self.msm.recommendation_count, 2)

        trigger = self.msm.consume_recommendation_trigger()
        self.assertIsNotNone(trigger)
        self.assertEqual(trigger["reason"], "20_second_stable_mood_change")
        self.assertEqual(trigger["emotion"], "Sad")

    # ------------------------------------------------------------------
    # TEST 6: More Than 20 Seconds (Single Update Guarantee)
    # ------------------------------------------------------------------
    def test_06_more_than_20_seconds_single_update(self):
        """Sad remains for 30 seconds.
        Only ONE recommendation update occurs (at 20s), not at 21, 22, 23... 30s."""
        t0 = 1000.0
        for i in range(26):
            self.msm.add_detection("Happy", 85.0, t0 + i)
        self.msm.consume_recommendation_trigger()

        # Sad for 30 seconds (i=1 to 31)
        trigger_times = []
        for i in range(1, 32):
            t = t0 + 25.0 + i
            if self.msm.add_detection("Sad", 85.0, t):
                trigger_times.append(t)
                self.msm.consume_recommendation_trigger()

        self.assertEqual(len(trigger_times), 1, "Must trigger exactly once for sustained emotion")
        self.assertEqual(self.msm.recommendation_count, 2)

    # ------------------------------------------------------------------
    # TEST 7: Candidate Reset
    # ------------------------------------------------------------------
    def test_07_candidate_reset(self):
        """Current Happy. Simulate Sad for 8s, Neutral for 3s, Sad for 5s.
        Sad timer restarts when Neutral appears, and restarts when Sad returns.
        No recommendation update occurs."""
        t0 = 1000.0
        for i in range(26):
            self.msm.add_detection("Happy", 85.0, t0 + i)
        self.msm.consume_recommendation_trigger()

        t_cur = t0 + 26.0
        # Sad for 8s
        for _ in range(8):
            self.assertFalse(self.msm.add_detection("Sad", 80.0, t_cur))
            t_cur += 1.0
        self.assertEqual(self.msm.candidate_emotion, "Sad")

        # Neutral for 3s -> Candidate switches to Neutral
        for _ in range(3):
            self.assertFalse(self.msm.add_detection("Neutral", 80.0, t_cur))
            t_cur += 1.0
        self.assertEqual(self.msm.candidate_emotion, "Neutral")

        # Sad for 5s -> Candidate switches back to Sad, timer restarted!
        for _ in range(5):
            self.assertFalse(self.msm.add_detection("Sad", 80.0, t_cur))
            t_cur += 1.0
        self.assertEqual(self.msm.candidate_emotion, "Sad")
        self.assertEqual(self.msm.current_recommendation_emotion, "Happy")
        self.assertEqual(self.msm.recommendation_count, 1)

    # ------------------------------------------------------------------
    # TEST 8: Return to Original Mood
    # ------------------------------------------------------------------
    def test_08_return_to_original_mood(self):
        """Current Happy. Simulate Sad for 10s, then Happy.
        Candidate is cancelled (reset to None). No recommendation update."""
        t0 = 1000.0
        for i in range(26):
            self.msm.add_detection("Happy", 85.0, t0 + i)
        self.msm.consume_recommendation_trigger()

        t_cur = t0 + 26.0
        # Sad for 10s
        for _ in range(10):
            self.assertFalse(self.msm.add_detection("Sad", 80.0, t_cur))
            t_cur += 1.0
        self.assertEqual(self.msm.candidate_emotion, "Sad")

        # Return to Happy
        self.assertFalse(self.msm.add_detection("Happy", 85.0, t_cur))
        self.assertIsNone(self.msm.candidate_emotion)
        self.assertIsNone(self.msm.candidate_emotion_start_time)
        self.assertEqual(self.msm.current_recommendation_emotion, "Happy")
        self.assertEqual(self.msm.recommendation_count, 1)

    # ------------------------------------------------------------------
    # TEST 9: Rapid Fluctuations
    # ------------------------------------------------------------------
    def test_09_rapid_fluctuations(self):
        """Simulate rapid emotion jitter: Happy, Sad, Neutral, Angry, Happy...
        No recommendation update occurs."""
        t0 = 1000.0
        for i in range(26):
            self.msm.add_detection("Happy", 85.0, t0 + i)
        self.msm.consume_recommendation_trigger()

        sequence = ["Happy", "Sad", "Neutral", "Angry", "Happy", "Sad", "Neutral", "Happy"]
        t_cur = t0 + 26.0
        for emo in sequence:
            self.assertFalse(self.msm.add_detection(emo, 80.0, t_cur))
            t_cur += 1.0

        self.assertEqual(self.msm.current_recommendation_emotion, "Happy")
        self.assertEqual(self.msm.recommendation_count, 1)

    # ------------------------------------------------------------------
    # TEST 10: Improving Mood (Informational Status)
    # ------------------------------------------------------------------
    def test_10_improving_mood_informational(self):
        """Current Sad. Simulate Neutral -> Happy.
        Status shows 'Improving Mood' (valence Happy > Sad), recommendation list does not change."""
        t0 = 1000.0
        for i in range(26):
            self.msm.add_detection("Sad", 85.0, t0 + i)
        self.msm.consume_recommendation_trigger()
        self.assertEqual(self.msm.current_recommendation_emotion, "Sad")

        # Neutral appears (valence 0 > -1)
        self.msm.add_detection("Neutral", 80.0, t0 + 27.0)
        self.assertEqual(self.msm.mood_trend, "Improving Mood")
        self.assertEqual(self.msm.current_recommendation_emotion, "Sad")
        self.assertEqual(self.msm.recommendation_count, 1)

        # Happy appears (valence 2 > -1)
        self.msm.add_detection("Happy", 85.0, t0 + 30.0)
        self.assertEqual(self.msm.mood_trend, "Improving Mood")
        self.assertEqual(self.msm.current_recommendation_emotion, "Sad")
        self.assertEqual(self.msm.recommendation_count, 1)

    # ------------------------------------------------------------------
    # TEST 11: Declining Mood (Informational Status)
    # ------------------------------------------------------------------
    def test_11_declining_mood_informational(self):
        """Current Happy. Simulate Neutral -> Sad.
        Status shows 'Mood Declining' (valence Sad < Happy), no recommendation update unless stable 20s."""
        t0 = 1000.0
        for i in range(26):
            self.msm.add_detection("Happy", 85.0, t0 + i)
        self.msm.consume_recommendation_trigger()
        self.assertEqual(self.msm.current_recommendation_emotion, "Happy")

        # Neutral appears (valence 0 < 2)
        self.msm.add_detection("Neutral", 80.0, t0 + 27.0)
        self.assertEqual(self.msm.mood_trend, "Mood Declining")
        self.assertEqual(self.msm.current_recommendation_emotion, "Happy")

        # Sad appears for 10s (valence -1 < 2)
        for i in range(10):
            self.msm.add_detection("Sad", 80.0, t0 + 30.0 + i)
            self.assertEqual(self.msm.mood_trend, "Mood Declining")

        self.assertEqual(self.msm.current_recommendation_emotion, "Happy")
        self.assertEqual(self.msm.recommendation_count, 1)

    # ------------------------------------------------------------------
    # TEST 12: Low-Confidence Fluctuations
    # ------------------------------------------------------------------
    def test_12_low_confidence_fluctuations(self):
        """Simulate low-confidence emotion changes (< 30.0%).
        No false recommendation update; low-confidence detections ignored."""
        t0 = 1000.0
        for i in range(26):
            self.msm.add_detection("Happy", 85.0, t0 + i)
        self.msm.consume_recommendation_trigger()

        # Send low-confidence Angry detections (confidence=15.0 < 30.0)
        for i in range(25):
            triggered = self.msm.add_detection("Angry", 15.0, t0 + 26.0 + i)
            self.assertFalse(triggered)

        self.assertIsNone(self.msm.candidate_emotion)
        self.assertEqual(self.msm.current_recommendation_emotion, "Happy")
        self.assertEqual(self.msm.recommendation_count, 1)

    # ------------------------------------------------------------------
    # TEST 13: Streamlit Rerun Persistence
    # ------------------------------------------------------------------
    def test_13_streamlit_rerun_persistence(self):
        """Simulate state preservation across multiple Streamlit rerun cycles.
        State, current emotion, candidate timer, and counts persist."""
        t0 = 1000.0
        for i in range(26):
            self.msm.add_detection("Happy", 85.0, t0 + i)
        self.msm.consume_recommendation_trigger()

        # Simulate candidate start
        self.msm.add_detection("Sad", 85.0, t0 + 30.0)
        self.assertEqual(self.msm.candidate_emotion, "Sad")
        saved_cand_time = self.msm.candidate_emotion_start_time

        # Simulate Streamlit session state survival (deep copy check)
        persisted_msm = copy.deepcopy(self.msm)
        self.assertEqual(persisted_msm.current_recommendation_emotion, "Happy")
        self.assertEqual(persisted_msm.candidate_emotion, "Sad")
        self.assertEqual(persisted_msm.candidate_emotion_start_time, saved_cand_time)
        self.assertEqual(persisted_msm.recommendation_count, 1)

        # Continue candidate on persisted object to 20s
        triggered = False
        for i in range(1, 21):
            t = t0 + 30.0 + i
            if persisted_msm.add_detection("Sad", 85.0, t):
                triggered = True
                break

        self.assertTrue(triggered)
        self.assertEqual(persisted_msm.current_recommendation_emotion, "Sad")
        self.assertEqual(persisted_msm.recommendation_count, 2)

    # ------------------------------------------------------------------
    # TEST 14: Recommendation Count (Exactly 5 Songs)
    # ------------------------------------------------------------------
    def test_14_recommendation_count_exactly_5(self):
        """Every recommendation update must generate exactly 5 verified songs."""
        music_player = MusicPlayer()
        recommender = AIRecommenderEngine(music_player=music_player)

        # Fallback catalog recommendation
        result = recommender._generate_fallback_recommendations(
            dominant_emotion="Happy",
            confidence=85.0,
            language="English",
            genre="Pop",
            artist="",
            reason="unit_test"
        )
        tracks = result.get("tracks", [])
        self.assertEqual(len(tracks), 5, f"Expected 5 tracks, got {len(tracks)}")
        for t in tracks:
            self.assertTrue(t.get("verified"))
            self.assertTrue(t.get("youtube_video_id"))

    # ------------------------------------------------------------------
    # TEST 15: YouTube Verification (Only Verified Tracks Returned)
    # ------------------------------------------------------------------
    def test_15_youtube_verification_only_verified(self):
        """Mock YouTube responses and verify only verified tracks are displayed."""
        yt = YouTubeService()
        # Test real known track in catalog
        verified_track = yt.search_and_verify("Happy", "Pharrell Williams")
        self.assertTrue(verified_track.verified)
        self.assertEqual(verified_track.youtube_video_id, "ZbZSe6N_BXs")

        # Test fake unverified track
        fake_track = yt.search_and_verify("FakeSongNonExistentTitle9999", "FakeArtist9999")
        self.assertFalse(fake_track.verified)
        self.assertEqual(fake_track.youtube_video_id, "")

    # ------------------------------------------------------------------
    # TEST 16: Gemini Failure (Fallback Works)
    # ------------------------------------------------------------------
    def test_16_gemini_failure_fallback_works(self):
        """Mock Gemini failure: recommender falls back to language-curated catalog."""
        music_player = MusicPlayer()
        recommender = AIRecommenderEngine(music_player=music_player)

        with patch.object(recommender, "_create_completion", side_effect=RuntimeError("Mock Gemini 500 Error")):
            result = recommender.recommend(
                dominant_emotion="Sad",
                confidence=80.0,
                language="English",
                genre="Pop"
            )
            self.assertEqual(result.get("source"), "curated_fallback")
            self.assertEqual(len(result.get("tracks", [])), 5)
            self.assertTrue(all(t.get("verified") for t in result["tracks"]))

    # ------------------------------------------------------------------
    # TEST 17: YouTube API Failure (Curated Fallback Works)
    # ------------------------------------------------------------------
    def test_17_youtube_api_failure_fallback_works(self):
        """Mock YouTube API failure/quota exhaustion: returns verified catalog tracks."""
        yt = YouTubeService()
        # Even with no API key or failed network, catalog resolution works
        with patch.object(yt, "_search_via_api", return_value=None):
            track = yt.search_and_verify("Sunflower", "Post Malone")
            self.assertTrue(track.verified)
            self.assertEqual(track.youtube_video_id, "ApXoWvfEYVU")

    # ------------------------------------------------------------------
    # TEST 18: Multilingual Guard
    # ------------------------------------------------------------------
    def test_18_multilingual_guard_intact(self):
        """Test language validation for all supported languages."""
        recommender = AIRecommenderEngine(music_player=MusicPlayer())

        # English songs in Telugu request should fail validation
        english_songs = [
            {"title": "Shape of You", "artist": "Ed Sheeran"},
            {"title": "Blinding Lights", "artist": "The Weeknd"}
        ]
        is_valid, msg = recommender._validate_songs_language(english_songs, "Telugu")
        self.assertFalse(is_valid)

        # Non-English songs in Telugu should pass
        telugu_songs = [
            {"title": "Butta Bomma", "artist": "Armaan Malik"},
            {"title": "Samajavaragamana", "artist": "Sid Sriram"}
        ]
        is_valid, msg = recommender._validate_songs_language(telugu_songs, "Telugu")
        self.assertTrue(is_valid)

        # Test catalog coverage for all 6 supported languages
        for lang in ["english", "hindi", "telugu", "tamil", "malayalam", "kannada"]:
            self.assertIn(lang, LANGUAGE_MOOD_FALLBACK_CATALOG)
            self.assertIn("Happy", LANGUAGE_MOOD_FALLBACK_CATALOG[lang])
            self.assertIn("Sad", LANGUAGE_MOOD_FALLBACK_CATALOG[lang])


def run_unit_tests():
    suite = unittest.TestLoader().loadTestsFromTestCase(TestMoodStateMachine)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == "__main__":
    import sys
    success = run_unit_tests()
    sys.exit(0 if success else 1)
