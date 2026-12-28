"""
Mood Stability State Machine for Emotion-Music AI.

Replaces repeating 25-second recommendation timers with a two-phase mood stability model:
- Phase 1 (INITIAL_ANALYSIS): First 25 seconds aggregates initial mood, generates 5 initial songs.
- Phase 2 (MONITORING & CANDIDATE_MOOD): Continuous tracking. Recommendations NEVER regenerate
  simply because 25 seconds passed. Recommendations ONLY update when a DIFFERENT emotion remains
  continuously stable for 20 seconds.
"""

from collections import Counter
from dataclasses import dataclass
from enum import Enum
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

VALENCE_MAP: Dict[str, int] = {
    "Disgust": -3,
    "Angry": -2,
    "Fear": -2,
    "Sad": -1,
    "Neutral": 0,
    "Surprise": 1,
    "Happy": 2
}

EMOTION_EMOJIS: Dict[str, str] = {
    "Happy": "😊",
    "Sad": "😢",
    "Angry": "😡",
    "Fear": "😨",
    "Surprise": "😲",
    "Neutral": "😐",
    "Disgust": "🤢"
}


class MoodState(str, Enum):
    INITIAL_ANALYSIS = "INITIAL_ANALYSIS"
    INITIAL_RECOMMENDATION = "INITIAL_RECOMMENDATION"
    MONITORING = "MONITORING"
    CANDIDATE_MOOD = "CANDIDATE_MOOD"
    UPDATE_RECOMMENDATION = "UPDATE_RECOMMENDATION"


@dataclass
class EmotionObservation:
    emotion: str
    confidence: float
    timestamp: float


class MoodStateMachine:
    """
    Manages emotion stability tracking, candidate mood transition timers,
    mood status indication, and recommendation trigger events.
    """

    def __init__(
        self,
        initial_window_seconds: float = 25.0,
        stability_threshold_seconds: float = 20.0,
        min_confidence: float = 30.0
    ) -> None:
        self.initial_window_seconds = initial_window_seconds
        self.stability_threshold_seconds = stability_threshold_seconds
        self.min_confidence = min_confidence

        self.state: MoodState = MoodState.INITIAL_ANALYSIS
        self.initial_start_time: Optional[float] = None
        self.initial_observations: List[EmotionObservation] = []

        self.current_recommendation_emotion: Optional[str] = None
        self.previous_emotion: Optional[str] = None

        self.candidate_emotion: Optional[str] = None
        self.candidate_emotion_start_time: Optional[float] = None
        self._last_logged_stability_sec: int = -1

        self.recommendation_count: int = 0
        self.should_generate_recommendation: bool = False
        self.recommendation_reason: Optional[str] = None

        self.latest_detected_emotion: str = ""
        self.latest_confidence: float = 0.0
        self.latest_scores: Dict[str, float] = {
            "Happy": 0.0, "Sad": 0.0, "Angry": 0.0,
            "Fear": 0.0, "Surprise": 0.0, "Neutral": 0.0, "Disgust": 0.0
        }

        self.status_message: str = "Analyzing Initial Mood"
        self.mood_trend: str = "Mood Stable"
        self.telemetry_history: List[Dict[str, Any]] = []

    @property
    def latest_emotion(self) -> str:
        """Alias for latest_detected_emotion."""
        return self.latest_detected_emotion

    def add_detection(
        self,
        emotion: str,
        confidence: float,
        timestamp: float,
        scores: Optional[Dict[str, float]] = None
    ) -> bool:
        """
        Ingests a frame-level emotion detection.
        Returns True if this detection triggered a recommendation generation event.
        """
        if not emotion or float(confidence) < self.min_confidence:
            return False

        norm_emotion = emotion.capitalize()
        self.latest_detected_emotion = norm_emotion
        self.latest_confidence = float(confidence)
        if scores:
            self.latest_scores = {k.capitalize(): float(v) for k, v in scores.items()}

        # ------------------------------------------------------------------
        # PHASE 1: INITIAL 25-SECOND ANALYSIS
        # ------------------------------------------------------------------
        if self.state == MoodState.INITIAL_ANALYSIS:
            if self.initial_start_time is None:
                self.initial_start_time = timestamp
                logger.info("[MOOD] Initial analysis started")
                print(f"[MOOD] Initial analysis started at t={timestamp:.2f}", flush=True)

            self.initial_observations.append(
                EmotionObservation(
                    emotion=norm_emotion,
                    confidence=float(confidence),
                    timestamp=timestamp
                )
            )

            elapsed = timestamp - self.initial_start_time
            if elapsed < self.initial_window_seconds:
                self.status_message = f"Analyzing Initial Mood ({int(elapsed)}/{int(self.initial_window_seconds)}s)"
                return False

            # 25 seconds complete! Determine dominant emotion via majority vote + confidence weighting
            counts = Counter(obs.emotion for obs in self.initial_observations)
            weighted_scores: Dict[str, float] = {}
            for obs in self.initial_observations:
                weighted_scores[obs.emotion] = weighted_scores.get(obs.emotion, 0.0) + float(obs.confidence)
            # Rank primarily by confidence-weighted total, breaking ties by observation count
            initial_dominant = max(
                weighted_scores.keys(),
                key=lambda emo: (weighted_scores[emo], counts[emo])
            )
            win_weight = weighted_scores[initial_dominant]

            logger.info("[MOOD] Initial 25-second analysis complete")
            logger.info(
                "[MOOD] Initial stable emotion: %s (count=%d, weighted_conf=%.1f)",
                initial_dominant.upper(), counts[initial_dominant], win_weight
            )
            logger.info("[RECOMMENDATION] Generating initial 5 songs")
            logger.info("[MOOD] Current recommendation emotion: %s", initial_dominant.upper())
            print(
                f"[MOOD] Initial 25-second analysis complete. Dominant: {initial_dominant} "
                f"(count={counts[initial_dominant]}, weighted={win_weight:.1f})",
                flush=True
            )
            print(f"[RECOMMENDATION] Generating initial 5 songs for {initial_dominant}", flush=True)

            self.current_recommendation_emotion = initial_dominant
            self.previous_emotion = None
            self.recommendation_count = 1
            self.should_generate_recommendation = True
            self.recommendation_reason = "initial_25_second_analysis"
            self.status_message = "Updating Recommendations"
            self.mood_trend = "Mood Stable"
            self.state = MoodState.INITIAL_RECOMMENDATION

            self._record_telemetry(
                reason=self.recommendation_reason,
                previous_emotion=None,
                new_emotion=initial_dominant,
                timestamp=timestamp
            )
            return True

        # If currently waiting for recommendation update consumption
        if self.state in (MoodState.INITIAL_RECOMMENDATION, MoodState.UPDATE_RECOMMENDATION):
            if self.should_generate_recommendation:
                return False

        # ------------------------------------------------------------------
        # PHASE 2: CONTINUOUS MONITORING & STABILITY TRACKING
        # ------------------------------------------------------------------
        curr_rec = self.current_recommendation_emotion

        # CASE A: Detected emotion matches current recommendation emotion
        if norm_emotion == curr_rec:
            if self.candidate_emotion is not None:
                logger.info(
                    "[MOOD] Candidate reset: %s -> %s (returned to current recommendation emotion)",
                    self.candidate_emotion.upper(), norm_emotion.upper()
                )
                print(f"[MOOD] Candidate reset: {self.candidate_emotion} -> {norm_emotion}", flush=True)
                self.candidate_emotion = None
                self.candidate_emotion_start_time = None
                self._last_logged_stability_sec = -1

            self.state = MoodState.MONITORING
            self.status_message = "Mood Stable"
            self.mood_trend = "Mood Stable"
            return False

        # CASE B: Detected emotion is DIFFERENT from current recommendation emotion
        # Subcase B1: New or different candidate emotion
        if self.candidate_emotion != norm_emotion:
            if self.candidate_emotion is not None:
                logger.info(
                    "[MOOD] Candidate reset: %s -> %s",
                    self.candidate_emotion.upper(), norm_emotion.upper()
                )
                print(f"[MOOD] Candidate reset: {self.candidate_emotion} -> {norm_emotion}", flush=True)
            else:
                logger.info("[MOOD] Candidate emotion detected: %s", norm_emotion.upper())
                print(f"[MOOD] Candidate emotion detected: {norm_emotion}", flush=True)

            self.candidate_emotion = norm_emotion
            self.candidate_emotion_start_time = timestamp
            self._last_logged_stability_sec = 0
            self.state = MoodState.CANDIDATE_MOOD
            self._update_mood_trend(norm_emotion)
            self.status_message = f"Monitoring Mood Change (0/{int(self.stability_threshold_seconds)}s)"
            return False

        # Subcase B2: Candidate emotion continues!
        if self.candidate_emotion == norm_emotion and self.candidate_emotion_start_time is not None:
            stability_duration = timestamp - self.candidate_emotion_start_time
            cur_sec = int(stability_duration)

            if cur_sec > self._last_logged_stability_sec and cur_sec in [5, 8, 10, 14, 15, 18, 20]:
                logger.info("[MOOD] Candidate stability: %d/20 sec", min(cur_sec, 20))
                print(f"[MOOD] Candidate stability: {min(cur_sec, 20)}/20 sec", flush=True)
                self._last_logged_stability_sec = cur_sec

            self._update_mood_trend(norm_emotion)

            # Check if 20 seconds continuously stable
            if stability_duration >= self.stability_threshold_seconds:
                prev = self.current_recommendation_emotion
                new_emo = self.candidate_emotion

                logger.info("[MOOD] Stable mood change confirmed: %s -> %s", prev.upper(), new_emo.upper())
                logger.info("[RECOMMENDATION] Updating recommendation set")
                print(f"[MOOD] Stable mood change confirmed: {prev} -> {new_emo}", flush=True)
                print(f"[RECOMMENDATION] Updating recommendation set for {new_emo}", flush=True)

                self.previous_emotion = prev
                self.current_recommendation_emotion = new_emo
                self.candidate_emotion = None
                self.candidate_emotion_start_time = None
                self._last_logged_stability_sec = -1

                self.state = MoodState.UPDATE_RECOMMENDATION
                self.should_generate_recommendation = True
                self.recommendation_reason = "20_second_stable_mood_change"
                self.recommendation_count += 1
                self.status_message = "Updating Recommendations"
                self.mood_trend = "Mood Stable"

                self._record_telemetry(
                    reason=self.recommendation_reason,
                    previous_emotion=prev,
                    new_emotion=new_emo,
                    timestamp=timestamp
                )
                return True
            else:
                self.status_message = f"Monitoring Mood Change ({int(stability_duration)}/{int(self.stability_threshold_seconds)}s)"
                return False

        return False

    def consume_recommendation_trigger(self) -> Optional[Dict[str, Any]]:
        """
        If a recommendation generation event was triggered, returns the metadata
        and resets the trigger flag. Transitions state to MONITORING.
        """
        if not self.should_generate_recommendation:
            return None

        self.should_generate_recommendation = False
        trigger_info = {
            "emotion": self.current_recommendation_emotion,
            "previous_emotion": self.previous_emotion,
            "reason": self.recommendation_reason,
            "count": self.recommendation_count,
            "confidence": self.latest_confidence
        }
        self.state = MoodState.MONITORING
        self.status_message = "Mood Stable"
        return trigger_info

    def get_timeline(self) -> List[Dict[str, Any]]:
        """Returns timeline records for UI rendering."""
        return list(self.telemetry_history)

    def get_stability_progress(self, current_time: float) -> Tuple[float, int, int]:
        """
        Returns (progress_ratio [0.0, 1.0], current_seconds, target_seconds).
        """
        if self.state == MoodState.INITIAL_ANALYSIS:
            if self.initial_start_time is None:
                return 0.0, 0, int(self.initial_window_seconds)
            elapsed = max(0.0, current_time - self.initial_start_time)
            ratio = min(1.0, elapsed / self.initial_window_seconds)
            return ratio, int(elapsed), int(self.initial_window_seconds)

        if self.state == MoodState.CANDIDATE_MOOD and self.candidate_emotion_start_time is not None:
            elapsed = max(0.0, current_time - self.candidate_emotion_start_time)
            ratio = min(1.0, elapsed / self.stability_threshold_seconds)
            return ratio, int(elapsed), int(self.stability_threshold_seconds)

        return 0.0, 0, int(self.stability_threshold_seconds)

    def _update_mood_trend(self, candidate_emotion: str) -> None:
        """Updates informational mood trend (Improving Mood vs Mood Declining)."""
        curr = self.current_recommendation_emotion
        if not curr:
            self.mood_trend = "Mood Stable"
            return

        v_curr = VALENCE_MAP.get(curr, 0)
        v_cand = VALENCE_MAP.get(candidate_emotion, 0)

        if v_cand > v_curr:
            self.mood_trend = "Improving Mood"
        elif v_cand < v_curr:
            self.mood_trend = "Mood Declining"
        else:
            self.mood_trend = "Monitoring Mood Change"

    def _record_telemetry(
        self,
        reason: str,
        previous_emotion: Optional[str],
        new_emotion: str,
        timestamp: float
    ) -> None:
        self.telemetry_history.append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(timestamp)),
            "reason": reason,
            "previous_emotion": previous_emotion,
            "new_emotion": new_emotion,
            "recommendation_count": self.recommendation_count
        })
