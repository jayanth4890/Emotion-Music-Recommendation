"""
Gemini-powered song recommendation engine.

The engine receives the dominant emotion and user preferences, asks Gemini
for JSON-only song recommendations, then verifies each song with official
YouTube video metadata through MusicPlayer / YouTubeService.
"""

import json
import logging
import os
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple, Set

from dotenv import load_dotenv
from music_player import MusicPlayer, Track

# Ensure environment variables are loaded
load_dotenv(override=True)

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None


logger = logging.getLogger(__name__)

SongSeed = Dict[str, str]
RecommendationData = Dict[str, Any]

# Known English song signatures to detect misclassified language responses
ENGLISH_ONLY_TITLES: Set[str] = {
    "happy", "can't stop the feeling!", "uptown funk", "good life",
    "walking on sunshine", "someone like you", "fix you", "all of me",
    "the night we met", "say something", "in the end", "believer",
    "break stuff", "chop suey!", "radioactive", "weightless", "breathe me",
    "river flows in you", "clair de lune", "sunflower", "blinding lights",
    "levitating", "electric feel", "safe and sound", "firework",
    "riptide", "counting stars", "budapest", "stolen dance", "bad guy",
    "stressed out", "heathens", "smooth criminal", "shape of you", "perfect"
}

ENGLISH_ONLY_ARTISTS: Set[str] = {
    "pharrell williams", "justin timberlake", "mark ronson", "onerepublic",
    "katrina and the waves", "adele", "coldplay", "john legend", "lord huron",
    "a great big world", "linkin park", "imagine dragons", "limp bizkit",
    "system of a down", "marconi union", "sia", "yiruma", "claude debussy",
    "post malone", "the weeknd", "dua lipa", "mgmt", "capital cities",
    "katy perry", "vance joy", "george ezra", "milky chance", "billie eilish",
    "twenty one pilots", "michael jackson", "ed sheeran"
}

# Mood and Language aware Fallback Catalog for English, Telugu, Hindi, Tamil, Malayalam, Kannada
LANGUAGE_MOOD_FALLBACK_CATALOG: Dict[str, Dict[str, List[Dict[str, str]]]] = {
    "telugu": {
        "Happy": [
            {"title": "Ramuloo Ramulaa", "artist": "Anurag Kulkarni"},
            {"title": "Samajavaragamana", "artist": "Sid Sriram"},
            {"title": "He's So Cute", "artist": "Madhu Priya"},
            {"title": "Chitti", "artist": "Jassie Gift"},
            {"title": "Seeti Maar", "artist": "Jaspreet Jasz"},
        ],
        "Sad": [
            {"title": "Vellipomaakey", "artist": "Sid Sriram"},
            {"title": "Undiporaadhey", "artist": "Sid Sriram"},
            {"title": "Priyathama Priyathama", "artist": "Chinmayi Sripaada"},
            {"title": "Emitemitemito", "artist": "Alphonse Joseph"},
            {"title": "Nee Pathamum", "artist": "Sid Sriram"},
        ],
        "Angry": [
            {"title": "Dookudu", "artist": "Shankar Mahadevan"},
            {"title": "Saaho Bang", "artist": "Badshah"},
            {"title": "Mass Maran", "artist": "Anirudh Ravichander"},
            {"title": "Rampa", "artist": "Devi Sri Prasad"},
            {"title": "Box Basset", "artist": "Thaman S"},
        ],
        "Fear": [
            {"title": "Fear Song", "artist": "Anirudh Ravichander"},
            {"title": "Komuram Bheemudo", "artist": "Kaala Bhairava"},
            {"title": "Aagamaan", "artist": "Keeravani"},
            {"title": "Shivuni Aana", "artist": "Keeravani"},
            {"title": "Dhee", "artist": "Keeravani"},
        ],
        "Surprise": [
            {"title": "Naa Roja Nuvve", "artist": "Hesham Abdul Wahab"},
            {"title": "Oo Antava Mava", "artist": "Indravathi Chauhan"},
            {"title": "Kurchi Madathapetti", "artist": "Thaman S"},
            {"title": "Srivalli", "artist": "Sid Sriram"},
            {"title": "Bullet Song", "artist": "Silambarasan TR"},
        ],
        "Neutral": [
            {"title": "Inkem Inkem Inkem Kaavaale", "artist": "Sid Sriram"},
            {"title": "Telusa Telusa", "artist": "Sameera Bharadwaj"},
            {"title": "Choosi Chudangane", "artist": "Sid Sriram"},
            {"title": "Ninne Ninne", "artist": "Armaan Malik"},
            {"title": "Butta Bomma", "artist": "Armaan Malik"},
        ],
        "Disgust": [
            {"title": "Daakko Daakko Meka", "artist": "Shivam"},
            {"title": "Reddy Ikkada Soodu", "artist": "Daler Mehndi"},
            {"title": "Top Lesi Poddi", "artist": "Geetha Madhuri"},
            {"title": "Blockbuster", "artist": "Nakash Aziz"},
            {"title": "Jigelu Rani", "artist": "Rela Kumar"},
        ],
    },
    "hindi": {
        "Happy": [
            {"title": "Gallan Goodiyaan", "artist": "Yashita Sharma"},
            {"title": "London Thumakda", "artist": "Labh Janjua"},
            {"title": "Subha Ho Gayi Mamu", "artist": "Shaan"},
            {"title": "Kala Chashma", "artist": "Amar Arshi"},
            {"title": "Badtameez Dil", "artist": "Bennie Dayal"},
        ],
        "Sad": [
            {"title": "Tum Hi Ho", "artist": "Arijit Singh"},
            {"title": "Channa Mereya", "artist": "Arijit Singh"},
            {"title": "Tujhe Kitna Chahne Lage", "artist": "Arijit Singh"},
            {"title": "Agar Tum Saath Ho", "artist": "Arijit Singh"},
            {"title": "Hamari Adhuri Kahani", "artist": "Arijit Singh"},
        ],
        "Angry": [
            {"title": "Apna Time Aayega", "artist": "Ranveer Singh"},
            {"title": "Zinda", "artist": "Siddharth Mahadevan"},
            {"title": "Sultan", "artist": "Sukhwinder Singh"},
            {"title": "Aarambh Hai Prachand", "artist": "Piyush Mishra"},
            {"title": "Chak De India", "artist": "Sukhwinder Singh"},
        ],
        "Fear": [
            {"title": "Bandeya", "artist": "Arijit Singh"},
            {"title": "Khairiyat", "artist": "Arijit Singh"},
            {"title": "Kun Faya Kun", "artist": "A. R. Rahman"},
            {"title": "Luka Chuppi", "artist": "Lata Mangeshkar"},
            {"title": "Bulleya", "artist": "Papon"},
        ],
        "Surprise": [
            {"title": "Kesariya", "artist": "Arijit Singh"},
            {"title": "Ghungroo", "artist": "Arijit Singh"},
            {"title": "Nashe Si Chhad Gayi", "artist": "Arijit Singh"},
            {"title": "Kar Gayi Chull", "artist": "Badshah"},
            {"title": "Jai Jai Shivshankar", "artist": "Vishal Dadlani"},
        ],
        "Neutral": [
            {"title": "Raabta", "artist": "Arijit Singh"},
            {"title": "Pehla Pyaar", "artist": "Armaan Malik"},
            {"title": "Tera Ban Jaunga", "artist": "Akhil Sachdeva"},
            {"title": "Shayad", "artist": "Arijit Singh"},
            {"title": "Ilahi", "artist": "Arijit Singh"},
        ],
        "Disgust": [
            {"title": "Swag Se Swagat", "artist": "Vishal Dadlani"},
            {"title": "Dilliwaali Girlfriend", "artist": "Arijit Singh"},
            {"title": "Hookah Bar", "artist": "Himesh Reshammiya"},
            {"title": "Abhi Toh Party Shuru Hui Hai", "artist": "Badshah"},
            {"title": "Tamma Tamma Again", "artist": "Bappi Lahiri"},
        ],
    },
    "tamil": {
        "Happy": [
            {"title": "Vaathi Coming", "artist": "Anirudh Ravichander"},
            {"title": "Arabic Kuthu", "artist": "Anirudh Ravichander"},
            {"title": "Rowdy Baby", "artist": "Dhanush"},
            {"title": "Chellamma", "artist": "Anirudh Ravichander"},
            {"title": "Enjoy Enjaami", "artist": "Dhee"},
        ],
        "Sad": [
            {"title": "Munbe Vaa", "artist": "Shreya Ghoshal"},
            {"title": "Maruvaarthai", "artist": "Sid Sriram"},
            {"title": "Thalli Pogathey", "artist": "Sid Sriram"},
            {"title": "Nenjukkul Peidhidum", "artist": "Hariharan"},
            {"title": "Po Veepo", "artist": "Anirudh Ravichander"},
        ],
        "Angry": [
            {"title": "Naa Ready", "artist": "Anirudh Ravichander"},
            {"title": "Hukum", "artist": "Anirudh Ravichander"},
            {"title": "Surviva", "artist": "Anirudh Ravichander"},
            {"title": "Bloody Sweet", "artist": "Anirudh Ravichander"},
            {"title": "Verithanam", "artist": "Vijay"},
        ],
        "Fear": [
            {"title": "Kannya", "artist": "Anirudh Ravichander"},
            {"title": "Vikram Title Track", "artist": "Anirudh Ravichander"},
            {"title": "New York Nagaram", "artist": "A. R. Rahman"},
            {"title": "Aaromale", "artist": "A. R. Rahman"},
            {"title": "Uyire", "artist": "A. R. Rahman"},
        ],
        "Surprise": [
            {"title": "Aalaporan Thamizhan", "artist": "A. R. Rahman"},
            {"title": "Kavaliyya", "artist": "Anirudh Ravichander"},
            {"title": "Private Party", "artist": "Anirudh Ravichander"},
            {"title": "Bujji", "artist": "Anirudh Ravichander"},
            {"title": "Katchi Sera", "artist": "Sai Abhyankkar"},
        ],
        "Neutral": [
            {"title": "Unakkenna Venum Sollu", "artist": "Benny Dayal"},
            {"title": "Visiri", "artist": "Sid Sriram"},
            {"title": "Kannazhaga", "artist": "Dhanush"},
            {"title": "Malare", "artist": "Vijay Yesudas"},
            {"title": "Neela Vanam", "artist": "Vijay Prakash"},
        ],
        "Disgust": [
            {"title": "Danga Maari Oodhari", "artist": "Dhanush"},
            {"title": "Aaluma Doluma", "artist": "Anirudh Ravichander"},
            {"title": "Sodakku", "artist": "Anirudh Ravichander"},
            {"title": "Local Boys", "artist": "Dhanush"},
            {"title": "Maari Thara Local", "artist": "Dhanush"},
        ],
    },
    "malayalam": {
        "Happy": [
            {"title": "Jimikki Kammal", "artist": "Vineeth Sreenivasan"},
            {"title": "Pala Palli", "artist": "Atul Narukara"},
            {"title": "Kudukku", "artist": "Vineeth Sreenivasan"},
            {"title": "Parudeesa", "artist": "Sushin Shyam"},
            {"title": "Illuminati", "artist": "Dabzee"},
        ],
        "Sad": [
            {"title": "Malare", "artist": "Vijay Yesudas"},
            {"title": "Uyiril Thodum", "artist": "Sooraj Santhosh"},
            {"title": "Pavizha Mazha", "artist": "K. S. Harisankar"},
            {"title": "Akale", "artist": "Jokie"},
            {"title": "Mizhiyil Ninnu", "artist": "Shahabaz Aman"},
        ],
        "Angry": [
            {"title": "Aadharanjali", "artist": "Sushin Shyam"},
            {"title": "Ranam Title Track", "artist": "Jakes Bejoy"},
            {"title": "Lucifer Anthem", "artist": "Deepak Dev"},
            {"title": "Kuthanthram", "artist": "Sushin Shyam"},
            {"title": "Driving Licence", "artist": "Neha Nair"},
        ],
        "Fear": [
            {"title": "Aaro Nenjil", "artist": "Gowry Lekshmi"},
            {"title": "Vathakkara", "artist": "Sushin Shyam"},
            {"title": "Cherathukal", "artist": "Sithara Krishnakumar"},
            {"title": "Nee Himamazhayai", "artist": "K. S. Harisankar"},
            {"title": "Kisa Pathiyil", "artist": "Sachin Balu"},
        ],
        "Surprise": [
            {"title": "Darshana", "artist": "Hesham Abdul Wahab"},
            {"title": "Manavalan Thaggar", "artist": "Dabzee"},
            {"title": "Jaada", "artist": "Hesham Abdul Wahab"},
            {"title": "Neela Nilave", "artist": "Kapil Kapilan"},
            {"title": "Onakka Munthiri", "artist": "Divya Vineeth"},
        ],
        "Neutral": [
            {"title": "Thumbi Vaa", "artist": "S. Janaki"},
            {"title": "Kanne Kalaimane", "artist": "K. J. Yesudas"},
            {"title": "Aradhike", "artist": "Sooraj Santhosh"},
            {"title": "Lailakame", "artist": "Haricharan"},
            {"title": "Natholi", "artist": "Vineeth Sreenivasan"},
        ],
        "Disgust": [
            {"title": "Karthaave", "artist": "Dabzee"},
            {"title": "Thallumaala Pattu", "artist": "Tovino Thomas"},
            {"title": "Naran Theme", "artist": "Deepak Dev"},
            {"title": "Chotta Mumbai Theme", "artist": "Rahul Raj"},
            {"title": "Don Theme", "artist": "Gopi Sundar"},
        ],
    },
    "kannada": {
        "Happy": [
            {"title": "Belageddu", "artist": "Vijay Prakash"},
            {"title": "Ra Ra Rakkamma", "artist": "Nakash Aziz"},
            {"title": "Dance Open the Hair", "artist": "Chandan Shetty"},
            {"title": "Salaam Rocky Bhai", "artist": "Vijay Prakash"},
            {"title": "Singara Siriye", "artist": "Vijay Prakash"},
        ],
        "Sad": [
            {"title": "Anisuthide", "artist": "Sonu Nigam"},
            {"title": "Neene Modalu", "artist": "Shreya Ghoshal"},
            {"title": "Ninna Raja Naanu", "artist": "Armaan Malik"},
            {"title": "Mungaru Maleye", "artist": "Sonu Nigam"},
            {"title": "Usire Usire", "artist": "Rajesh Krishnan"},
        ],
        "Angry": [
            {"title": "Sulthana", "artist": "Mohan Krishna"},
            {"title": "Toofan", "artist": "KGF Chorus"},
            {"title": "Tagaru Banthu Tagaru", "artist": "Anthony Daasan"},
            {"title": "Monster Song", "artist": "Adithi Sagar"},
            {"title": "Dheera Dheera", "artist": "Ananya Bhat"},
        ],
        "Fear": [
            {"title": "Varaha Roopam", "artist": "Sai Vignesh"},
            {"title": "Mehabooba", "artist": "Ananya Bhat"},
            {"title": "Kantara Theme", "artist": "B. Ajaneesh Loknath"},
            {"title": "Gagana Nee", "artist": "Suchetha Basrur"},
            {"title": "KGF Theme", "artist": "Ravi Basrur"},
        ],
        "Surprise": [
            {"title": "Ondu Malebillu", "artist": "Armaan Malik"},
            {"title": "Hands Up", "artist": "Vijay Prakash"},
            {"title": "Yenammi Yenammi", "artist": "Vijay Prakash"},
            {"title": "Soul of KGF", "artist": "Ananya Bhat"},
            {"title": "Pasitaan", "artist": "Chandan Shetty"},
        ],
        "Neutral": [
            {"title": "Open Hair", "artist": "Vijay Prakash"},
            {"title": "Nielena", "artist": "Sonu Nigam"},
            {"title": "Sananje", "artist": "Sonu Nigam"},
            {"title": "Ello Jogappa", "artist": "P. B. Sreenivas"},
            {"title": "Kanasalu", "artist": "Vijay Prakash"},
        ],
        "Disgust": [
            {"title": "Karabu", "artist": "Chandan Shetty"},
            {"title": "Nodivalandava", "artist": "Armaan Malik"},
            {"title": "3 Peg", "artist": "Chandan Shetty"},
            {"title": "Chuttu Chuttu", "artist": "Ravindra Soragavi"},
            {"title": "Chowka", "artist": "Vijay Prakash"},
        ],
    },
    "english": {
        "Happy": [
            {"title": "Happy", "artist": "Pharrell Williams"},
            {"title": "Can't Stop the Feeling!", "artist": "Justin Timberlake"},
            {"title": "Uptown Funk", "artist": "Mark Ronson"},
            {"title": "Good Life", "artist": "OneRepublic"},
            {"title": "Walking on Sunshine", "artist": "Katrina and the Waves"},
        ],
        "Sad": [
            {"title": "Someone Like You", "artist": "Adele"},
            {"title": "Fix You", "artist": "Coldplay"},
            {"title": "All of Me", "artist": "John Legend"},
            {"title": "The Night We Met", "artist": "Lord Huron"},
            {"title": "Say Something", "artist": "A Great Big World"},
        ],
        "Angry": [
            {"title": "In the End", "artist": "Linkin Park"},
            {"title": "Believer", "artist": "Imagine Dragons"},
            {"title": "Break Stuff", "artist": "Limp Bizkit"},
            {"title": "Chop Suey!", "artist": "System of a Down"},
            {"title": "Radioactive", "artist": "Imagine Dragons"},
        ],
        "Fear": [
            {"title": "Weightless", "artist": "Marconi Union"},
            {"title": "Breathe Me", "artist": "Sia"},
            {"title": "River Flows in You", "artist": "Yiruma"},
            {"title": "Clair de Lune", "artist": "Claude Debussy"},
            {"title": "Sunflower", "artist": "Post Malone"},
        ],
        "Surprise": [
            {"title": "Blinding Lights", "artist": "The Weeknd"},
            {"title": "Levitating", "artist": "Dua Lipa"},
            {"title": "Electric Feel", "artist": "MGMT"},
            {"title": "Safe and Sound", "artist": "Capital Cities"},
            {"title": "Firework", "artist": "Katy Perry"},
        ],
        "Neutral": [
            {"title": "Sunflower", "artist": "Post Malone"},
            {"title": "Riptide", "artist": "Vance Joy"},
            {"title": "Counting Stars", "artist": "OneRepublic"},
            {"title": "Budapest", "artist": "George Ezra"},
            {"title": "Stolen Dance", "artist": "Milky Chance"},
        ],
        "Disgust": [
            {"title": "Bad Guy", "artist": "Billie Eilish"},
            {"title": "Stressed Out", "artist": "Twenty One Pilots"},
            {"title": "Heathens", "artist": "Twenty One Pilots"},
            {"title": "Smooth Criminal", "artist": "Michael Jackson"},
            {"title": "Believer", "artist": "Imagine Dragons"},
        ],
    },
}


# Emotion-to-Musical Profiles for acoustic and affective matching
EMOTION_MUSICAL_PROFILES: Dict[str, Dict[str, str]] = {
    "Happy": {
        "musical_goal": "Maintain or elevate high positive energy, celebration, and joy.",
        "musical_characteristics": "Upbeat tempo (115-135 BPM), major key tonality, bouncy rhythms, vibrant brass or bright synths.",
        "recommended_genres": "Pop, Funk, Dance-Pop, High-Energy Regional Beats"
    },
    "Sad": {
        "musical_goal": "Provide empathetic resonance, emotional processing, and gentle comforting.",
        "musical_characteristics": "Slow tempo (60-85 BPM), acoustic piano or strings, minor keys, evocative melodies, reflective depth.",
        "recommended_genres": "Acoustic, Indie Folk, Soul, Melodic Ballads"
    },
    "Angry": {
        "musical_goal": "Channel, discharge, and cathartically release intense frustration or aggressive energy.",
        "musical_characteristics": "Driving fast tempo (120-160 BPM), distorted guitars, punchy percussion, powerful vocals, high dynamics.",
        "recommended_genres": "Hard Rock, Alternative Metal, Energetic Hip-Hop, High-Tempo Regional Anthem"
    },
    "Neutral": {
        "musical_goal": "Provide balanced, smooth, focused, and pleasant background listening.",
        "musical_characteristics": "Moderate tempo (90-110 BPM), groovy basslines, laid-back acoustic instruments, warm melodic hooks.",
        "recommended_genres": "Indie Pop, Neo-Soul, Lo-Fi, Smooth Folk"
    },
    "Fear": {
        "musical_goal": "Ground, soothe, and ease anxiety into reassuring calm.",
        "musical_characteristics": "Gentle, ambient, soft acoustic textures, soothing tempos, warm reassuring harmonies.",
        "recommended_genres": "Ambient, Ambient Pop, Gentle Acoustic, Calming Soundscapes"
    },
    "Surprise": {
        "musical_goal": "Engage high attention with lively, dynamic, and unexpected sonic textures.",
        "musical_characteristics": "Playful rhythms, catchy synth drops, dynamic tempo shifts, exhilarating hooks.",
        "recommended_genres": "Electro-Pop, Synthwave, Dance, Nu-Disco"
    },
    "Disgust": {
        "musical_goal": "Disrupt unpleasant affect with edgy, assertive, and captivating bass-heavy grooves.",
        "musical_characteristics": "Gritty basslines, sharp syncopated beats, alternative stylings, confident cadence.",
        "recommended_genres": "Alternative Pop, Grunge, Alt-Hip Hop, Dark Pop"
    }
}


class AIRecommenderEngine:
    """Generates cached Gemini song picks and merges them with preview tracks."""

    RESPONSE_SCHEMA: Dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "mood_summary": {"type": "string"},
            "ai_insight": {"type": "string"},
            "songs": {
                "type": "array",
                "minItems": 5,
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "title": {"type": "string"},
                        "artist": {"type": "string"},
                        "language": {"type": "string"},
                    },
                    "required": ["title", "artist", "language"],
                },
            },
        },
        "required": ["mood_summary", "ai_insight", "songs"],
    }

    FALLBACK_MODELS: List[str] = [
        "gemini-3.6-flash",
        "gemini-3.1-flash-lite",
        "gemini-2.5-pro",
    ]

    def __init__(
        self,
        music_player: MusicPlayer,
        model: Optional[str] = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.music_player = music_player
        configured_model = model or os.getenv("GEMINI_MODEL", self.FALLBACK_MODELS[0])
        self.model = configured_model
        self._model_candidates = [configured_model] + [
            candidate for candidate in self.FALLBACK_MODELS if candidate != configured_model
        ]
        self.timeout_seconds = timeout_seconds
        self._cache: Dict[Any, RecommendationData] = {}

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            try:
                import streamlit as st
                if hasattr(st, "secrets") and "GEMINI_API_KEY" in st.secrets:
                    api_key = str(st.secrets["GEMINI_API_KEY"])
            except Exception:
                pass
        self._client = None

        if api_key:
            logger.info("GEMINI_API_KEY loaded successfully (key len=%d)", len(api_key))
        else:
            logger.warning("GEMINI_API_KEY is not set in environment.")

        if self._is_configured_api_key(api_key) and genai is not None:
            try:
                http_opts = None
                if types is not None and hasattr(types, "HttpOptions") and self.timeout_seconds:
                    http_opts = types.HttpOptions(timeout=int(self.timeout_seconds * 1000))
                self._client = genai.Client(api_key=api_key, http_options=http_opts) if http_opts else genai.Client(api_key=api_key)
                logger.info(
                    "Gemini client initialized with preferred model: %s (timeout=%.1fs)",
                    self.model,
                    self.timeout_seconds,
                )
            except Exception as e:
                logger.error("Failed to initialize Gemini client: %s", e)
                self._client = None
        else:
            if genai is None:
                logger.warning("Google Gen AI SDK is not installed.")

    def recommend(
        self,
        dominant_emotion: str,
        confidence: float,
        language: str = "",
        genre: str = "",
        artist: str = "",
        current_time_of_day: Optional[str] = None,
        exclude_video_ids: Optional[Set[str]] = None,
        exclude_titles: Optional[Set[str]] = None,
        liked_titles: Optional[Set[str]] = None,
        disliked_titles: Optional[Set[str]] = None,
    ) -> RecommendationData:
        """Return Gemini song recommendations strictly enforcing requested language, feedback, and deduplication."""

        time_of_day = current_time_of_day or self._time_of_day()
        excluded_vids = set(exclude_video_ids or set())
        disliked_norm = {t.lower().strip() for t in (disliked_titles or set()) if t}
        liked_clean = [t.strip() for t in (liked_titles or set()) if t and t.strip()]
        excluded_titles = {t.lower().strip() for t in (exclude_titles or set()) if t} | disliked_norm

        cache_key = self._cache_key(
            dominant_emotion,
            language,
            genre,
            artist,
            time_of_day,
            tuple(sorted(excluded_vids)) + tuple(sorted(disliked_norm))
        )
        if cache_key in self._cache:
            logger.info("Returning cached recommendations for key: %s", cache_key)
            return self._cache[cache_key]

        logger.info(
            "Generating recommendations: language='%s', dominant_emotion='%s', confidence=%.1f%%, genre='%s', artist='%s', model='%s', excluded_vids=%d",
            language, dominant_emotion, confidence, genre, artist, self.model, len(excluded_vids)
        )

        is_multilingual = (language or "").strip().lower() in ("", "any", "multilingual", "all languages", "multilingual (all languages)")

        if self._client is None:
            logger.warning("Gemini client unavailable. Using curated mood recommendations for language '%s'.", language)
            data = self._generate_fallback_recommendations(
                dominant_emotion=dominant_emotion,
                confidence=confidence,
                language=language,
                genre=genre,
                artist=artist,
                reason="Gemini API key or client is not available.",
                exclude_video_ids=excluded_vids,
                exclude_titles=excluded_titles,
            )
            self._cache[cache_key] = data
            self._log_recommendation_diagnostic(dominant_emotion, language, data, candidates_count=5, prev_removed=len(excluded_vids))
            return data

        try:
            messages = self._build_messages(
                dominant_emotion=dominant_emotion,
                confidence=confidence,
                language=language,
                genre=genre,
                artist=artist,
                current_time_of_day=time_of_day,
                exclude_titles=excluded_titles,
                liked_titles=set(liked_clean),
            )
            logger.info("Sending initial request to Gemini model '%s'", self.model)
            content = self._create_completion(messages)

            parsed = self._parse_response_content(content)
            songs_returned = parsed.get("songs", [])
            logger.info("Gemini returned initial songs: %s", songs_returned)

            # Response validation for requested language constraint
            valid, reason = self._validate_songs_language(songs_returned, language)
            logger.info("Language validation result for language '%s': valid=%s, reason='%s'", language, valid, reason)

            if not valid:
                logger.warning(
                    "Language constraint violated for '%s': %s. Regenerating once with strict prompt.",
                    language, reason
                )
                retry_messages = self._build_messages(
                    dominant_emotion=dominant_emotion,
                    confidence=confidence,
                    language=language,
                    genre=genre,
                    artist=artist,
                    current_time_of_day=time_of_day,
                    strict_retry=True,
                    exclude_titles=excluded_titles,
                    liked_titles=set(liked_clean),
                )
                retry_content = self._create_completion(retry_messages)
                retry_parsed = self._parse_response_content(retry_content)
                retry_songs = retry_parsed.get("songs", [])
                logger.info("Gemini retry returned songs: %s", retry_songs)

                retry_valid, retry_reason = self._validate_songs_language(retry_songs, language)
                logger.info("Language validation result for retry (language '%s'): valid=%s, reason='%s'", language, retry_valid, retry_reason)

                if retry_valid:
                    parsed = retry_parsed
                    songs_returned = retry_songs
                else:
                    logger.warning("Gemini retry failed language validation (%s). Falling back to curated language catalog.", retry_reason)
                    data = self._generate_fallback_recommendations(
                        dominant_emotion=dominant_emotion,
                        confidence=confidence,
                        language=language,
                        genre=genre,
                        artist=artist,
                        reason=f"Gemini output failed language validation for {language}.",
                        exclude_video_ids=excluded_vids,
                        exclude_titles=excluded_titles,
                    )
                    self._cache[cache_key] = data
                    self._log_recommendation_diagnostic(dominant_emotion, language, data, candidates_count=len(songs_returned), prev_removed=len(excluded_vids))
                    return data

            # Exclude candidate songs that match previously recommended titles
            filtered_songs = []
            for s in songs_returned:
                if (s.get("title") or "").lower().strip() not in excluded_titles:
                    filtered_songs.append(s)

            verified_tracks = self._fetch_tracks(filtered_songs, language)

            # Deduplicate and filter out previously seen video IDs
            deduped_tracks = []
            seen_ids = set()
            dup_removed = 0
            prev_removed = 0
            for trk in verified_tracks:
                vid = trk.get("youtube_video_id")
                if not vid:
                    continue
                if vid in excluded_vids:
                    prev_removed += 1
                    continue
                if vid in seen_ids:
                    dup_removed += 1
                    continue
                seen_ids.add(vid)
                deduped_tracks.append(trk)

            verified_tracks = deduped_tracks

            # Multilingual diversity guard
            if is_multilingual:
                unique_langs = {t.get("language", "").lower() for t in verified_tracks if t.get("language")}
                if len(unique_langs) < 3:
                    logger.info("Multilingual diversity check: only %d distinct languages. Backfilling.", len(unique_langs))
                    all_langs = ["Telugu", "Hindi", "English", "Tamil", "Malayalam", "Kannada"]
                    missing_langs = [l for l in all_langs if l.lower() not in unique_langs]
                    for m_lang in missing_langs:
                        extra = self.music_player.youtube_service.get_curated_tracks_by_emotion_and_language(
                            emotion=dominant_emotion,
                            language=m_lang,
                            exclude_video_ids=excluded_vids | seen_ids,
                            limit=1
                        )
                        for et in extra:
                            if et.youtube_video_id and et.youtube_video_id not in seen_ids:
                                verified_tracks.append(self._track_to_dict(et))
                                seen_ids.add(et.youtube_video_id)
                                break
                        if len({t.get("language", "").lower() for t in verified_tracks if t.get("language")}) >= 3:
                            break

            # Guarantee exactly 5 verified tracks
            if len(verified_tracks) < 5:
                logger.info(
                    "Only %d candidate songs passed verification. Topping up from verified catalog.",
                    len(verified_tracks)
                )
                extra = self.music_player.youtube_service.get_curated_tracks_by_emotion_and_language(
                    emotion=dominant_emotion,
                    language="" if is_multilingual else language,
                    exclude_video_ids=excluded_vids | seen_ids,
                    limit=5 - len(verified_tracks)
                )
                for et in extra:
                    if et.youtube_video_id and et.youtube_video_id not in seen_ids:
                        verified_tracks.append(self._track_to_dict(et))
                        seen_ids.add(et.youtube_video_id)
                    if len(verified_tracks) == 5:
                        break

            parsed["tracks"] = verified_tracks[:5]
            parsed["source"] = "ai"
            parsed["error_message"] = ""
            self._cache[cache_key] = parsed

            self._log_recommendation_diagnostic(
                dominant_emotion,
                language,
                parsed,
                candidates_count=len(songs_returned),
                dup_removed=dup_removed,
                prev_removed=prev_removed
            )
            return parsed

        except Exception as exc:
            logger.warning("Gemini recommendation API call failed (%s: %s). Using language-curated picks.", type(exc).__name__, exc)
            traceback.print_exc()

            data = self._generate_fallback_recommendations(
                dominant_emotion=dominant_emotion,
                confidence=confidence,
                language=language,
                genre=genre,
                artist=artist,
                reason=f"Gemini API request failed ({type(exc).__name__}: {exc}).",
                exclude_video_ids=excluded_vids,
                exclude_titles=excluded_titles,
            )
            self._cache[cache_key] = data
            self._log_recommendation_diagnostic(dominant_emotion, language, data, candidates_count=5, prev_removed=len(excluded_vids))
            return data

    def _log_recommendation_diagnostic(
        self,
        emotion: str,
        language: str,
        data: Dict[str, Any],
        candidates_count: int = 5,
        dup_removed: int = 0,
        prev_removed: int = 0,
    ) -> None:
        final_tracks = data.get("tracks", [])
        langs = list({t.get("language") for t in final_tracks if t.get("language")})
        logger.info(
            "[RECOMMENDATION] emotion=%s | language=%s | source=%s | candidates=%d | verified=%d | duplicates_removed=%d | previously_seen_removed=%d | final=%d | languages=%s",
            emotion,
            language or "Multilingual",
            data.get("source", "unknown"),
            candidates_count,
            len(final_tracks),
            dup_removed,
            prev_removed,
            len(final_tracks),
            langs
        )

    def _create_completion(self, messages: List[Dict[str, str]]) -> str:
        prompt = self._messages_to_prompt(messages)
        last_error: Optional[Exception] = None

        for candidate_model in self._model_candidates:
            try:
                response = self._client.models.generate_content(
                    model=candidate_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_json_schema=self.RESPONSE_SCHEMA,
                    ),
                )
                if candidate_model != self.model:
                    logger.info("Using Gemini fallback model: %s", candidate_model)
                    self.model = candidate_model
                return response.text or "{}"
            except Exception as exc:
                last_error = exc
                err_msg = str(exc)
                if "401" in err_msg or "UNAUTHENTICATED" in err_msg:
                    logger.error("Gemini authentication failed (401 UNAUTHENTICATED): %s", exc)
                    break
                elif "404" in err_msg or "NOT_FOUND" in err_msg:
                    logger.warning("Gemini model '%s' not found or deprecated (404 NOT_FOUND), trying next candidate: %s", candidate_model, exc)
                else:
                    logger.warning("Gemini model '%s' failed (%s), trying next candidate: %s", candidate_model, type(exc).__name__, exc)

        raise RuntimeError(f"All Gemini model candidates failed: {last_error}")

    def _build_messages(
        self,
        dominant_emotion: str,
        confidence: float,
        language: str,
        genre: str,
        artist: str,
        current_time_of_day: str,
        strict_retry: bool = False,
        exclude_titles: Optional[Set[str]] = None,
        liked_titles: Optional[Set[str]] = None,
    ) -> List[Dict[str, str]]:
        target_lang = (language or "").strip()
        is_multilingual = target_lang.lower() in ("", "any", "multilingual", "all languages", "multilingual (all languages)")

        emotion_profile = EMOTION_MUSICAL_PROFILES.get(
            (dominant_emotion or "Neutral").capitalize(),
            EMOTION_MUSICAL_PROFILES["Neutral"]
        )

        if is_multilingual:
            lang_directive = (
                "MULTILINGUAL MODE REQUIREMENT: You MUST recommend songs across AT LEAST 3 DIFFERENT LANGUAGES "
                "selected from: Telugu, Hindi, Tamil, Malayalam, Kannada, English. "
                "Do NOT recommend all songs in just 1 or 2 languages. Each song object MUST include its 'language' field."
            )
        elif strict_retry:
            lang_directive = (
                f"CRITICAL MANDATORY CONSTRAINT: Recommend songs ONLY in {target_lang}. "
                f"DO NOT recommend any English, Hindi, or non-{target_lang} songs under any circumstances. "
                f"Language is a STRICT requirement. Every single song in 'songs' MUST be a real commercially released {target_lang} song. "
                f"Each song object MUST include 'language': '{target_lang}'."
            )
        else:
            lang_directive = (
                f"MANDATORY CONSTRAINT: Recommend songs ONLY in the requested language ({target_lang}). "
                f"Language is a strict mandatory constraint, NOT a preference. "
                f"Never mix languages. Do NOT recommend English songs when {target_lang} is requested. "
                f"Each song object MUST include 'language': '{target_lang}'."
            )

        exclusions_directive = ""
        if exclude_titles:
            sample_exclusions = list(exclude_titles)[:20]
            exclusions_directive = (
                f"PREVIOUSLY PLAYED OR DISLIKED SONGS TO EXCLUDE: Do NOT recommend any of the following songs: "
                f"{', '.join(sample_exclusions)}. Recommend completely fresh, distinct songs."
            )

        likes_directive = ""
        if liked_titles:
            sample_likes = list(liked_titles)[:10]
            likes_directive = (
                f"USER TASTE SIGNAL (LIKED SONGS): The user enjoyed {', '.join(sample_likes)}. "
                f"Pick different songs with a similarly appealing style without repeating those titles."
            )

        system_prompt = (
            "You are an expert music curator specializing in global, Indian, and regional music. Return JSON only.\n"
            "Recommend real, commercially released songs that have official YouTube music videos or official audio.\n"
            "Do not invent fake song titles or artists.\n"
            f"EMOTION MUSIC PROFILE FOR {dominant_emotion.upper()}:\n"
            f"- Musical Goal: {emotion_profile['musical_goal']}\n"
            f"- Musical Characteristics: {emotion_profile['musical_characteristics']}\n"
            f"- Recommended Genres: {emotion_profile['recommended_genres']}\n"
            f"{lang_directive}\n"
            f"{exclusions_directive}\n"
            f"{likes_directive}\n"
            "Do not use markdown, explanations, or code fences."
        )

        user_prompt = json.dumps(
            {
                "dominant_emotion": dominant_emotion or "Neutral",
                "confidence_percentage": round(float(confidence), 1),
                "requested_language": "Multilingual (>=3 languages)" if is_multilingual else target_lang,
                "genre_preference": genre or "Any",
                "favorite_artist": artist or "Any",
                "current_time_of_day": current_time_of_day,
                "required_json_shape": {
                    "mood_summary": f"short user-facing mood summary for {dominant_emotion}",
                    "ai_insight": "why these songs fit the user's emotional state",
                    "songs": [
                        {"title": "Real Song Title", "artist": "Official Artist", "language": "Telugu/Hindi/English/etc."},
                    ],
                },
            }
        )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _validate_songs_language(self, songs: List[SongSeed], requested_language: str) -> Tuple[bool, str]:
        req_lang = (requested_language or "").strip().lower()
        if not req_lang or req_lang in ("any", "english", "multilingual", "all languages", "multilingual (all languages)"):
            return True, "Language is Any, English, or Multilingual"

        if not songs:
            return False, "No songs returned"

        non_english_languages = {"telugu", "hindi", "tamil", "malayalam", "kannada"}
        known_languages = non_english_languages | {"english"}

        for song in songs:
            title = (song.get("title") or "").strip().lower()
            artist = (song.get("artist") or "").strip().lower()
            declared_lang = (song.get("language") or "").strip().lower()

            # Cross-regional guard: reject if the returned language tag explicitly contradicts the request
            if declared_lang in known_languages and req_lang in known_languages and declared_lang != req_lang:
                return False, (
                    f"Song '{song.get('title')}' by '{song.get('artist')}' has language "
                    f"'{song.get('language')}', expected '{requested_language}'"
                )

            if req_lang in non_english_languages:
                # Check if song is a known English song
                if title in ENGLISH_ONLY_TITLES or artist in ENGLISH_ONLY_ARTISTS:
                    return False, f"Song '{song.get('title')}' by '{song.get('artist')}' is known to be English, not {requested_language}"

        return True, f"All songs passed language validation for {requested_language}"

    def _messages_to_prompt(self, messages: List[Dict[str, str]]) -> str:
        return "\n\n".join(f"{message['role'].upper()}:\n{message['content']}" for message in messages)

    def _parse_response_content(self, content_str: str) -> RecommendationData:
        clean_content = content_str.strip()
        if clean_content.startswith("```"):
            lines = clean_content.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            clean_content = "\n".join(lines).strip()

        raw_data = json.loads(clean_content)
        return self._parse_response(raw_data)

    def _parse_response(self, raw_data: Dict[str, Any]) -> RecommendationData:
        songs = raw_data.get("songs", [])
        cleaned_songs: List[SongSeed] = []
        if isinstance(songs, list):
            for song in songs:
                if not isinstance(song, dict):
                    continue
                title = str(song.get("title") or "").strip()
                artist = str(song.get("artist") or "").strip()
                song_lang = str(song.get("language") or "").strip()
                if title and artist:
                    item: SongSeed = {"title": title, "artist": artist}
                    if song_lang:
                        item["language"] = song_lang
                    cleaned_songs.append(item)

        if not cleaned_songs:
            raise ValueError("Gemini response did not include usable songs.")

        return {
            "mood_summary": str(raw_data.get("mood_summary") or "Your mood is ready for music.").strip(),
            "ai_insight": str(raw_data.get("ai_insight") or "These songs were selected for your latest emotion window.").strip(),
            "songs": cleaned_songs[:8],
            "tracks": [],
            "source": "ai",
            "error_message": "",
        }

    def _generate_fallback_recommendations(
        self,
        dominant_emotion: str,
        confidence: float,
        language: str,
        genre: str,
        artist: str,
        reason: str,
        exclude_video_ids: Optional[Set[str]] = None,
        exclude_titles: Optional[Set[str]] = None,
    ) -> RecommendationData:
        emotion_key = (dominant_emotion or "Neutral").capitalize()
        raw_lang = (language or "").strip()
        is_multilingual = raw_lang.lower() in ("", "any", "multilingual", "all languages", "multilingual (all languages)")
        excluded_vids = set(exclude_video_ids or set())
        excluded_titles = {t.lower() for t in (exclude_titles or set())}

        verified_tracks: List[Dict[str, Any]] = []
        seen_vids: Set[str] = set()
        artist_filter = (artist or "").strip().lower()

        def _is_excluded_title(trk: Track) -> bool:
            return bool(excluded_titles) and (trk.title or "").strip().lower() in excluded_titles

        def _prefer_artist(tracks_list: List[Track]) -> List[Track]:
            if not artist_filter:
                return tracks_list
            matching = [t for t in tracks_list if artist_filter in (t.artist or "").lower()]
            others = [t for t in tracks_list if artist_filter not in (t.artist or "").lower()]
            return matching + others

        if is_multilingual:
            # Pick across distinct languages for the emotion (e.g. Telugu, Hindi, English, Tamil, Malayalam, Kannada)
            multi_languages = ["Telugu", "Hindi", "English", "Tamil", "Malayalam", "Kannada"]
            for lang in multi_languages:
                if len(verified_tracks) >= 5:
                    break
                cand_tracks = _prefer_artist(self.music_player.youtube_service.get_curated_tracks_by_emotion_and_language(
                    emotion=emotion_key,
                    language=lang,
                    exclude_video_ids=excluded_vids | seen_vids,
                    limit=5
                ))
                for trk in cand_tracks:
                    if trk.youtube_video_id and trk.youtube_video_id not in seen_vids and not _is_excluded_title(trk):
                        trk_dict = self._track_to_dict(trk)
                        verified_tracks.append(trk_dict)
                        seen_vids.add(trk.youtube_video_id)
                        break

            # If still < 5, top up with any tracks matching emotion
            if len(verified_tracks) < 5:
                extra = _prefer_artist(self.music_player.youtube_service.get_curated_tracks_by_emotion_and_language(
                    emotion=emotion_key,
                    language="",
                    exclude_video_ids=excluded_vids | seen_vids,
                    limit=10
                ))
                for trk in extra:
                    if trk.youtube_video_id and trk.youtube_video_id not in seen_vids and not _is_excluded_title(trk):
                        verified_tracks.append(self._track_to_dict(trk))
                        seen_vids.add(trk.youtube_video_id)
                        if len(verified_tracks) >= 5:
                            break
        else:
            # Single language requested
            target_lang = raw_lang.capitalize()
            cand_tracks = _prefer_artist(self.music_player.youtube_service.get_curated_tracks_by_emotion_and_language(
                emotion=emotion_key,
                language=target_lang,
                exclude_video_ids=excluded_vids,
                limit=10
            ))
            for trk in cand_tracks:
                if trk.youtube_video_id and trk.youtube_video_id not in seen_vids and not _is_excluded_title(trk):
                    verified_tracks.append(self._track_to_dict(trk))
                    seen_vids.add(trk.youtube_video_id)
                    if len(verified_tracks) >= 5:
                        break

            # If still < 5, top up within same language
            if len(verified_tracks) < 5:
                extra = _prefer_artist(self.music_player.youtube_service.get_curated_tracks_by_emotion_and_language(
                    emotion="",
                    language=target_lang,
                    exclude_video_ids=excluded_vids | seen_vids,
                    limit=10
                ))
                for trk in extra:
                    if trk.youtube_video_id and trk.youtube_video_id not in seen_vids and not _is_excluded_title(trk):
                        verified_tracks.append(self._track_to_dict(trk))
                        seen_vids.add(trk.youtube_video_id)
                        if len(verified_tracks) >= 5:
                            break

        # Fallback guarantee: strictly 5 verified tracks
        if len(verified_tracks) < 5:
            extra = self.music_player.youtube_service.get_curated_tracks_by_emotion_and_language(
                emotion=emotion_key,
                language="",
                exclude_video_ids=seen_vids,
                limit=5 - len(verified_tracks)
            )
            for trk in extra:
                if trk.youtube_video_id not in seen_vids:
                    verified_tracks.append(self._track_to_dict(trk))
                    seen_vids.add(trk.youtube_video_id)

        verified_tracks = verified_tracks[:5]
        songs = [{"title": t["title"], "artist": t["artist"], "language": t.get("language", "")} for t in verified_tracks]

        genre_str = f" ({genre})" if genre and genre.lower() != "any" else ""
        lang_label = "multilingual" if is_multilingual else raw_lang.capitalize()
        mood_summary = f"{emotion_key} {lang_label} tracks matched to your current mood{genre_str}."
        ai_insight = f"Selected top {lang_label} tracks reflecting {emotion_key.lower()} facial expressions ({confidence:.1f}% confidence)."

        return {
            "mood_summary": mood_summary,
            "ai_insight": ai_insight,
            "songs": songs,
            "tracks": verified_tracks,
            "source": "curated_fallback",
            "error_message": "",
        }

    def _fetch_tracks(self, songs: List[SongSeed], default_language: str = "") -> List[Dict[str, Any]]:
        tracks: List[Dict[str, Any]] = []
        seen_ids = set()
        for song in songs:
            song_lang = song.get("language") or default_language
            track = self.music_player.fetch_track(title=song["title"], artist=song["artist"], language=song_lang)
            if getattr(track, "verified", False) and getattr(track, "youtube_video_id", ""):
                vid = track.youtube_video_id
                if vid not in seen_ids:
                    seen_ids.add(vid)
                    tracks.append(self._track_to_dict(track))
            else:
                logger.info("Skipping unverified YouTube track: '%s' by '%s'", song.get("title"), song.get("artist"))
        return tracks

    def _track_to_dict(self, track: Track) -> Dict[str, Any]:
        return {
            "title": track.title,
            "artist": track.artist,
            "language": getattr(track, "language", ""),
            "youtube_video_id": getattr(track, "youtube_video_id", ""),
            "youtube_url": getattr(track, "youtube_url", ""),
            "thumbnail_url": getattr(track, "thumbnail_url", ""),
            "channel_title": getattr(track, "channel_title", ""),
            "duration_label": getattr(track, "duration_label", ""),
            "match_score": getattr(track, "match_score", 0.0),
            "verified": getattr(track, "verified", False),
            "found": getattr(track, "found", False),
            "source": getattr(track, "source", "youtube"),
            "genre": getattr(track, "genre", ""),
            "emotion": getattr(track, "emotion", ""),
        }

    def _cache_key(
        self,
        dominant_emotion: str,
        language: str,
        genre: str,
        artist: str,
        current_time_of_day: str,
        excluded_ids: Tuple[str, ...] = (),
    ) -> Tuple[str, str, str, str, str, Tuple[str, ...]]:
        return (
            (dominant_emotion or "").strip().lower(),
            (language or "").strip().lower(),
            (genre or "").strip().lower(),
            (artist or "").strip().lower(),
            (current_time_of_day or "").strip().lower(),
            excluded_ids,
        )

    def _time_of_day(self) -> str:
        hour = int(time.strftime("%H"))
        if 5 <= hour < 12:
            return "Morning"
        if 12 <= hour < 17:
            return "Afternoon"
        if 17 <= hour < 21:
            return "Evening"
        return "Night"

    def _is_configured_api_key(self, api_key: Optional[str]) -> bool:
        if not api_key:
            return False
        stripped_key = api_key.strip()
        return bool(stripped_key and not stripped_key.startswith("<"))
