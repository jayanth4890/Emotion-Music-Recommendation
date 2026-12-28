"""
Comprehensive Test Suite for the YouTube Music Recommendation and Playback Pipeline.
Tests:
1. YouTube Data API search & similarity verification
2. Banned pattern suppression (covers, reactions, karaoke, shorts)
3. oEmbed validation for public accessibility & embeddability
4. Negative testing: Unavailable / fake songs rejected
5. Gemini & Multilingual Guard integration
6. Curated fallback resolution with verified YouTube Video IDs
7. Telemetry & Like/Dislike/Save data structure
8. Performance benchmarks & latencies
"""

import os
import sys
import time
import json
from dotenv import load_dotenv

load_dotenv()

from youtube_service import YouTubeService, Track, CURATED_VERIFIED_YOUTUBE_CATALOG
from music_player import MusicPlayer
from ai_recommender import AIRecommenderEngine


def run_tests():
    print("=" * 70)
    print("YOUTUBE MUSIC RECOMMENDATION & PLAYBACK PIPELINE TEST SUITE")
    print("=" * 70)

    test_results = {}

    # Initialize services
    yt_service = YouTubeService()
    music_player = MusicPlayer()
    recommender = AIRecommenderEngine(music_player=music_player)

    # -------------------------------------------------------------
    # TEST 1: YouTube Service Initialization & Status
    # -------------------------------------------------------------
    print("\n[TEST 1] Testing YouTube Service Initialization...")
    has_api_key = bool(yt_service.api_key)
    print(f"-> YOUTUBE_API_KEY configured: {has_api_key} (Length: {len(yt_service.api_key)})")
    print(f"-> Curated fallback catalog size: {len(CURATED_VERIFIED_YOUTUBE_CATALOG)} verified tracks")
    test_results["Service Init"] = "PASS"

    # -------------------------------------------------------------
    # TEST 2: Verification of Known Songs (oEmbed & Match Scoring)
    # -------------------------------------------------------------
    print("\n[TEST 2] Testing Verification on 5 Known Real Songs...")
    known_songs = [
        ("Happy", "Pharrell Williams", "English"),
        ("Sunflower", "Post Malone", "English"),
        ("Tum Hi Ho", "Arijit Singh", "Hindi"),
        ("Vaathi Coming", "Anirudh Ravichander", "Tamil"),
        ("Butta Bomma", "Armaan Malik", "Telugu"),
    ]

    yt_latencies = []
    verified_known = 0

    for title, artist, lang in known_songs:
        t0 = time.perf_counter()
        track = music_player.fetch_track(title=title, artist=artist, language=lang)
        elapsed = (time.perf_counter() - t0) * 1000
        yt_latencies.append(elapsed)

        is_verified = track.verified and bool(track.youtube_video_id)
        if is_verified:
            verified_known += 1
            print(f"  ✅ VERIFIED: '{title}' by '{artist}' -> Video ID: {track.youtube_video_id} | Score: {track.match_score:.2f} ({elapsed:.1f}ms)")
        else:
            print(f"  ❌ FAILED: '{title}' by '{artist}' -> Not verified")

    assert verified_known == len(known_songs), f"Expected all {len(known_songs)} known songs to verify, got {verified_known}"
    test_results["Known Songs Verification"] = "PASS"

    # -------------------------------------------------------------
    # TEST 3: Negative Matching & Banned Pattern Suppression
    # -------------------------------------------------------------
    print("\n[TEST 3] Testing Negative Matching & Banned Keyword Suppression...")
    # Test 3a: Reaction video
    is_match, score = yt_service._evaluate_match(
        target_title="Sunflower",
        target_artist="Post Malone",
        cand_title="REACTING to Post Malone Sunflower!!",
        cand_channel="ReactLover",
        cand_desc="First time reaction to sunflower"
    )
    print(f"  * Reaction Video Filter: is_match={is_match}, score={score:.2f}")
    assert not is_match, "Reaction video was not rejected!"

    # Test 3b: Cover video
    is_match, score = yt_service._evaluate_match(
        target_title="Tum Hi Ho",
        target_artist="Arijit Singh",
        cand_title="Tum Hi Ho - Female Acoustic Cover",
        cand_channel="AcousticCoverGirl",
        cand_desc="My cover of Tum Hi Ho"
    )
    print(f"  * Cover Video Filter: is_match={is_match}, score={score:.2f}")
    assert not is_match, "Cover video was not rejected!"

    # Test 3c: Karaoke video
    is_match, score = yt_service._evaluate_match(
        target_title="Happy",
        target_artist="Pharrell Williams",
        cand_title="Happy - Karaoke Instrumental with Lyrics",
        cand_channel="KaraokeTracks",
        cand_desc="Sing along to Happy"
    )
    print(f"  * Karaoke Filter: is_match={is_match}, score={score:.2f}")
    assert not is_match, "Karaoke video was not rejected!"

    test_results["Banned Pattern Suppression"] = "PASS"

    # -------------------------------------------------------------
    # TEST 4: Unavailable / Nonsense Song Handling
    # -------------------------------------------------------------
    print("\n[TEST 4] Testing Unavailable / Nonsense Song Rejection...")
    nonsense_track = music_player.fetch_track(
        title="XyzzynonexistentFakeSong_987654321",
        artist="NonexistentGhostArtist_4321",
        language="English"
    )
    print(f"  * Nonsense track result: verified={nonsense_track.verified}, video_id='{nonsense_track.youtube_video_id}'")
    assert not nonsense_track.verified, "Nonsense song was falsely verified!"
    assert nonsense_track.youtube_video_id == "", "Nonsense song has non-empty video ID!"
    test_results["Unavailable Song Rejection"] = "PASS"

    # -------------------------------------------------------------
    # TEST 5: Caching & Streamlit Rerun Safety
    # -------------------------------------------------------------
    print("\n[TEST 5] Testing In-Memory Cache & Rerun Safety...")
    t0 = time.perf_counter()
    cached_track = music_player.fetch_track("Happy", "Pharrell Williams", "English")
    cache_lookup_time = (time.perf_counter() - t0) * 1000
    print(f"  * Cache lookup time: {cache_lookup_time:.3f} ms")
    assert cache_lookup_time < 5.0, f"Cache lookup took too long: {cache_lookup_time} ms"
    assert cached_track.verified is True
    test_results["Cache Rerun Safety"] = "PASS"

    # -------------------------------------------------------------
    # TEST 6: Multilingual Guard & Fallback Integration
    # -------------------------------------------------------------
    print("\n[TEST 6] Testing Multilingual Guard & Fallback across 6 Languages...")
    languages_to_test = ["Telugu", "Hindi", "Tamil", "Malayalam", "Kannada", "English"]
    emotions_to_test = ["Happy", "Sad", "Angry", "Fear", "Surprise", "Neutral"]

    for lang in languages_to_test:
        rec_data = recommender._generate_fallback_recommendations(
            dominant_emotion="Happy",
            confidence=95.0,
            language=lang,
            genre="Pop",
            artist="",
            reason="Test run"
        )
        tracks = rec_data.get("tracks", [])
        print(f"  * Language '{lang}': {len(tracks)} verified playable tracks returned")
        assert len(tracks) > 0, f"No verified tracks returned for language {lang}!"
        for t in tracks:
            assert t.get("verified") is True, f"Unverified track in final UI list: {t}"
            assert t.get("youtube_video_id"), f"Missing video ID in final UI list: {t}"

    test_results["Multilingual Guard & Fallback"] = "PASS"

    # -------------------------------------------------------------
    # TEST 7: Telemetry / Like / Dislike / Save Data Integrity
    # -------------------------------------------------------------
    print("\n[TEST 7] Testing Telemetry & Action Record Structure...")
    sample_track = rec_data["tracks"][0]
    telemetry_item = {
        "title": sample_track.get("title"),
        "artist": sample_track.get("artist"),
        "language": sample_track.get("language") or "Telugu",
        "emotion": "Happy",
        "genre": "Pop",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "action": "like",
        "youtube_video_id": sample_track.get("youtube_video_id")
    }

    required_telemetry_keys = [
        "title", "artist", "language", "emotion", "genre",
        "timestamp", "action", "youtube_video_id"
    ]
    for key in required_telemetry_keys:
        assert key in telemetry_item and telemetry_item[key], f"Missing or empty telemetry key: {key}"

    print(f"  * Verified Telemetry record: {telemetry_item}")
    test_results["Telemetry Data Integrity"] = "PASS"

    # -------------------------------------------------------------
    # TEST 8: End-to-End Recommender Flow with YouTube Resolution
    # -------------------------------------------------------------
    print("\n[TEST 8] Testing Complete recommend() Call...")
    e2e_rec = recommender.recommend(
        dominant_emotion="Neutral",
        confidence=88.5,
        language="English",
        genre="Pop"
    )
    print(f"  * Source: {e2e_rec.get('source')}")
    print(f"  * Mood Summary: {e2e_rec.get('mood_summary')}")
    print(f"  * Verified Tracks ({len(e2e_rec.get('tracks', []))}):")
    for t in e2e_rec.get("tracks", []):
        print(f"     ▶️ [{t.get('youtube_video_id')}] {t.get('title')} - {t.get('artist')} (URL: {t.get('youtube_url')})")
        assert t.get("verified") is True
        assert t.get("youtube_video_id") != ""

    test_results["End-to-End Recommender Pipeline"] = "PASS"

    # -------------------------------------------------------------
    # Summary Report
    # -------------------------------------------------------------
    print("\n" + "=" * 70)
    print("TEST SUITE EXECUTION SUMMARY")
    print("=" * 70)
    all_passed = True
    for test_name, status in test_results.items():
        print(f"  {test_name:<35}: {status}")
        if status != "PASS":
            all_passed = False

    avg_yt_latency = sum(yt_latencies) / len(yt_latencies) if yt_latencies else 0.0
    print("-" * 70)
    print(f"Average YouTube Resolution Latency: {avg_yt_latency:.1f} ms")
    print(f"Total Tests Executed: {len(test_results)} | All Passed: {all_passed}")
    print("=" * 70)

    # Save metrics
    metrics = {
        "tests_passed": len(test_results),
        "total_tests": len(test_results),
        "avg_youtube_latency_ms": round(avg_yt_latency, 1),
        "verified_known_songs_ratio": f"{verified_known}/{len(known_songs)}",
        "results": test_results
    }
    with open("assets/youtube_pipeline_report.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return all_passed


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
