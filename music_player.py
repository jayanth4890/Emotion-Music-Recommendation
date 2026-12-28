"""
YouTube-backed Embedded Music Player and Track Resolver.

Resolves songs directly to official, verified YouTube videos for full
audio and video playback. Uses verified YouTube Video IDs for compliant,
native embedding in Streamlit.
"""

import logging
from youtube_service import YouTubeService, Track

logger = logging.getLogger(__name__)


class MusicPlayer:
    """
    Resolves AI-selected songs to verified YouTube tracks via YouTubeService.
    Serves as a clean facade over YouTubeService with built-in caching.
    """

    def __init__(self, timeout_seconds: float = 6.0) -> None:
        self.timeout_seconds = timeout_seconds
        self.youtube_service = YouTubeService(timeout_seconds=timeout_seconds)

    def fetch_track(self, title: str, artist: str, language: str = "") -> Track:
        """
        Resolves a song candidate to an official, verified YouTube Track.
        Returns a Track object with verified=True only if the song exists,
        matches title/artist criteria, and is confirmed embeddable via oEmbed.
        """
        logger.info(
            "Searching & verifying YouTube track: title='%s', artist='%s', language='%s'",
            title, artist, language
        )

        track = self.youtube_service.search_and_verify(
            title=title,
            artist=artist,
            language=language
        )

        if track and track.verified and track.youtube_video_id:
            logger.info(
                "YouTube match VERIFIED: '%s' by '%s' -> Video ID: %s (Score: %.2f)",
                track.title, track.artist, track.youtube_video_id, track.match_score
            )
        else:
            logger.warning(
                "YouTube verification FAILED for '%s' by '%s' (language='%s')",
                title, artist, language
            )

        return track

