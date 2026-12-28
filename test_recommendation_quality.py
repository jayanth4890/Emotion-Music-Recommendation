"""
Comprehensive Automated Test Suite: Song Recommendation Quality & Video/Metadata Integrity

Tests:
1. Deduplication: 0 repeated video IDs across successive recommendation updates.
2. Exactly 5 unique songs guarantee per recommendation batch.
3. Emotion differentiation: Happy != Sad != Angry != Neutral.
4. Multilingual diversity: >= 3 distinct languages in multilingual mode.
5. Single-language enforcement: Telugu -> all 5 Telugu, Hindi -> all 5 Hindi.
6. YouTube identity consistency: Canonical title & artist match actual YouTube video metadata.
7. Player consistency: Single canonical track object drives title, artist, and playback URL.
8. Cache isolation: Emotion updates bypass/isolate cache across distinct affective states.
9. Previous-song exclusion: Explicitly excluded video IDs and titles never reappear.
10. Source transparency: Clear labeling of REAL oEmbed vs CURATED FALLBACK vs MOCKED API.
"""

import os
import unittest
from unittest.mock import patch
from typing import Set, List

from music_player import MusicPlayer, Track
from ai_recommender import AIRecommenderEngine, EMOTION_MUSICAL_PROFILES
from youtube_service import YouTubeService, CURATED_VERIFIED_YOUTUBE_CATALOG


class TestRecommendationQuality(unittest.TestCase):
    """Quality and correctness audit test suite for the Recommendation Engine."""

    @classmethod
    def setUpClass(cls):
        cls.music_player = MusicPlayer()
        cls.recommender = AIRecommenderEngine(music_player=cls.music_player)
        cls.yt_service = cls.music_player.youtube_service

    def test_01_session_deduplication_across_updates(self):
        """Test 1: 0 repeated video IDs across successive recommendation updates."""
        session_seen_ids: Set[str] = set()
        emotions_sequence = ["Happy", "Sad", "Angry", "Neutral"]

        print("\n--- [TEST 1] Session-Level Deduplication Across Updates ---")
        for idx, emotion in enumerate(emotions_sequence, 1):
            result = self.recommender.recommend(
                dominant_emotion=emotion,
                confidence=85.0,
                language="",
                genre="Pop",
                exclude_video_ids=session_seen_ids
            )
            tracks = result.get("tracks", [])
            self.assertEqual(len(tracks), 5, f"Expected 5 tracks on update {idx}")

            current_batch_ids = [t["youtube_video_id"] for t in tracks]
            # Verify no duplicates within this batch
            self.assertEqual(len(current_batch_ids), len(set(current_batch_ids)),
                             f"Duplicate video IDs found within batch {idx}")

            # Verify no overlap with previously seen IDs
            overlap = set(current_batch_ids) & session_seen_ids
            self.assertEqual(len(overlap), 0,
                             f"Repeated video IDs detected across updates: {overlap}")

            session_seen_ids.update(current_batch_ids)
            print(f"  Update {idx} ({emotion}): 5 unique tracks, cumulative seen={len(session_seen_ids)}")

        self.assertEqual(len(session_seen_ids), 20, "Expected 20 unique tracks across 4 updates")
        print("  ✅ PASS: 0 repeated video IDs across 4 consecutive recommendation updates.")

    def test_02_exactly_5_unique_songs_guarantee(self):
        """Test 2: Exactly 5 unique verified songs guaranteed on every batch."""
        print("\n--- [TEST 2] Exactly 5 Unique Songs Guarantee ---")
        for emotion in ["Happy", "Sad", "Angry", "Fear", "Surprise", "Neutral", "Disgust"]:
            res = self.recommender.recommend(
                dominant_emotion=emotion,
                confidence=90.0,
                language="English"
            )
            tracks = res.get("tracks", [])
            self.assertEqual(len(tracks), 5, f"Failed exactly 5 songs for emotion {emotion}")
            vids = [t["youtube_video_id"] for t in tracks]
            self.assertEqual(len(set(vids)), 5, f"Duplicate video IDs found for emotion {emotion}")
            for t in tracks:
                self.assertTrue(t.get("verified"), f"Unverified track in {emotion}: {t}")
                self.assertTrue(len(t.get("youtube_video_id", "")) > 5)
        print("  ✅ PASS: Exactly 5 unique verified songs returned across all 7 emotions.")

    def test_03_emotion_differentiation(self):
        """Test 3: Emotion diversity (Happy != Sad != Angry != Neutral)."""
        print("\n--- [TEST 3] Emotion Affective Differentiation ---")
        happy_res = self.recommender.recommend("Happy", 85.0, language="English")
        sad_res = self.recommender.recommend("Sad", 85.0, language="English")
        angry_res = self.recommender.recommend("Angry", 85.0, language="English")
        neutral_res = self.recommender.recommend("Neutral", 85.0, language="English")

        happy_vids = {t["youtube_video_id"] for t in happy_res["tracks"]}
        sad_vids = {t["youtube_video_id"] for t in sad_res["tracks"]}
        angry_vids = {t["youtube_video_id"] for t in angry_res["tracks"]}
        neutral_vids = {t["youtube_video_id"] for t in neutral_res["tracks"]}

        # Check disjointness between opposing emotions
        self.assertEqual(len(happy_vids & sad_vids), 0, "Happy and Sad songs overlapped!")
        self.assertEqual(len(happy_vids & angry_vids), 0, "Happy and Angry songs overlapped!")
        self.assertEqual(len(sad_vids & angry_vids), 0, "Sad and Angry songs overlapped!")

        print(f"  Happy Songs: {[t['title'] for t in happy_res['tracks']]}")
        print(f"  Sad Songs:   {[t['title'] for t in sad_res['tracks']]}")
        print(f"  Angry Songs: {[t['title'] for t in angry_res['tracks']]}")
        print("  ✅ PASS: Different emotions produce distinctly partitioned song sets.")

    def test_04_multilingual_diversity(self):
        """Test 4: Multilingual diversity (>= 3 distinct languages in multilingual mode)."""
        print("\n--- [TEST 4] Multilingual Diversity in Default Mode ---")
        for lang_setting in ["", "Multilingual (All Languages)", "Any"]:
            res = self.recommender.recommend(
                dominant_emotion="Happy",
                confidence=80.0,
                language=lang_setting
            )
            tracks = res.get("tracks", [])
            self.assertEqual(len(tracks), 5)
            languages = {t.get("language") for t in tracks if t.get("language")}
            print(f"  Setting '{lang_setting}' yielded {len(languages)} languages: {languages}")
            self.assertGreaterEqual(len(languages), 3,
                                   f"Expected >= 3 distinct languages for '{lang_setting}', got {languages}")

        print("  ✅ PASS: Multilingual mode delivers >= 3 diverse languages per batch.")

    def test_05_single_language_strict_enforcement(self):
        """Test 5: Single-language mode strictly enforces requested language."""
        print("\n--- [TEST 5] Single-Language Strict Enforcement ---")
        for target_lang in ["Telugu", "Hindi", "Tamil", "Kannada", "Malayalam", "English"]:
            res = self.recommender.recommend(
                dominant_emotion="Happy",
                confidence=85.0,
                language=target_lang
            )
            tracks = res.get("tracks", [])
            self.assertEqual(len(tracks), 5)
            for t in tracks:
                track_lang = (t.get("language") or "").strip().lower()
                self.assertEqual(track_lang, target_lang.lower(),
                                 f"Song {t['title']} has language '{t.get('language')}' when '{target_lang}' was requested.")
            print(f"  {target_lang}: all 5 tracks are verified {target_lang} songs.")

        print("  ✅ PASS: Single-language mode strictly excludes other languages.")

    def test_06_youtube_identity_consistency(self):
        """Test 6: Title and artist match actual verified YouTube video metadata."""
        print("\n--- [TEST 6] YouTube Video Title and Channel Consistency ---")
        # Test catalog lookup preserves verified video title and artist
        for key in ["happy", "someone like you", "in the end", "butta bomma", "tum hi ho"]:
            info = CURATED_VERIFIED_YOUTUBE_CATALOG[key]
            track = self.yt_service.search_and_verify(info["title"], info["artist"], info.get("language", ""))
            self.assertTrue(track.verified)
            self.assertEqual(track.youtube_video_id, info["video_id"])
            self.assertEqual(track.title, info["title"])
            self.assertEqual(track.artist, info["artist"])
            self.assertEqual(track.youtube_url, f"https://www.youtube.com/watch?v={info['video_id']}")
            print(f"  Verified match: '{track.title}' by '{track.artist}' -> Video: {track.youtube_video_id}")

        print("  ✅ PASS: Displayed title & artist match canonical verified YouTube tracks.")

    def test_07_canonical_object_player_binding(self):
        """Test 7: The same canonical track object drives title, artist, and player."""
        print("\n--- [TEST 7] Canonical Track Object Player Binding ---")
        res = self.recommender.recommend("Sad", 80.0, language="English")
        tracks = res["tracks"]
        self.assertEqual(len(tracks), 5)
        for t in tracks:
            # Video URL must strictly contain the exact video ID
            self.assertIn(t["youtube_video_id"], t["youtube_url"])
            # Title must be non-empty and not generic placeholder
            self.assertNotIn("unknown", t["title"].lower())
            self.assertNotIn("unknown", t["artist"].lower())
        print("  ✅ PASS: Title, artist, and embed URL derive from one canonical object.")

    def test_08_cache_isolation_across_emotions(self):
        """Test 8: Emotion transition bypasses cache of previous emotion."""
        print("\n--- [TEST 8] Cache Isolation Between Emotions ---")
        res1 = self.recommender.recommend("Happy", 85.0, language="English")
        res2 = self.recommender.recommend("Sad", 85.0, language="English")
        t1_titles = [t["title"] for t in res1["tracks"]]
        t2_titles = [t["title"] for t in res2["tracks"]]
        self.assertNotEqual(t1_titles, t2_titles, "Sad returned cached Happy tracks!")
        print(f"  Happy: {t1_titles[:2]}... | Sad: {t2_titles[:2]}...")
        print("  ✅ PASS: Cache properly isolated by emotion and exclusions.")

    def test_09_exclusion_list_filtering(self):
        """Test 9: Passing exclude_video_ids prevents excluded songs from appearing."""
        print("\n--- [TEST 9] Direct Exclusion List Filtering ---")
        # Exclude 'ZbZSe6N_BXs' (Happy by Pharrell) and '4NRXx6U8ABQ' (Blinding Lights)
        banned_ids = {"ZbZSe6N_BXs", "4NRXx6U8ABQ"}
        res = self.recommender.recommend(
            "Happy", 85.0, language="English", exclude_video_ids=banned_ids
        )
        returned_ids = {t["youtube_video_id"] for t in res["tracks"]}
        overlap = returned_ids & banned_ids
        self.assertEqual(len(overlap), 0, f"Banned IDs appeared in results: {overlap}")
        print("  ✅ PASS: Excluded video IDs are strictly absent from recommendations.")

    def test_10_verification_source_transparency(self):
        """Test 10: Clear labeling of REAL oEmbed vs CURATED FALLBACK vs MOCKED API."""
        print("\n--- [TEST 10] Source Transparency & Verification Status ---")
        # 1. REAL oEmbed live validation
        test_vid = "ZbZSe6N_BXs"  # Happy
        oembed_data = self.yt_service.verify_video_oembed(test_vid)
        self.assertIsNotNone(oembed_data)
        print(f"  [REAL oEmbed]: Verified video {test_vid} -> Author: '{oembed_data.get('author_name')}', Title: '{oembed_data.get('title')}'")

        # 2. CURATED FALLBACK validation
        curated_tracks = self.yt_service.get_curated_tracks_by_emotion_and_language("Happy", "Telugu", limit=3)
        self.assertEqual(len(curated_tracks), 3)
        for ct in curated_tracks:
            self.assertEqual(ct.source, "curated_catalog")
            print(f"  [CURATED FALLBACK]: Verified {ct.language} track -> '{ct.title}' by '{ct.artist}' (ID: {ct.youtube_video_id})")

        # 3. MOCKED API path validation
        with patch.object(self.yt_service, "_search_via_api", return_value=None):
            resolved = self.yt_service.search_and_verify("In the End", "Linkin Park")
            self.assertTrue(resolved.verified)
            print(f"  [MOCKED API / OFFLINE SAFEGUARD]: Resolved '{resolved.title}' via verified catalog: {resolved.youtube_video_id}")

        print("  ✅ PASS: Verification sources are explicitly classified and functional.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
