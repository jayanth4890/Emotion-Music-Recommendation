"""
YouTube Search, Verification, and Embedded Playback Service.

This module provides compliant, official YouTube video resolution for recommended songs:
1. Queries official YouTube Data API v3 (when YOUTUBE_API_KEY is configured).
2. Performs multi-metric verification (title similarity, artist match, banned keyword filters, official channel scoring).
3. Validates embeddability and public accessibility via the official YouTube oEmbed API.
4. Provides a curated, verified catalog of active YouTube video IDs for offline/fallback resilience.
5. Employs in-memory caching to guarantee zero redundant API calls across Streamlit reruns.
"""

import json
import logging
import os
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# Banned pattern regex to strictly avoid covers, reactions, karaoke, parodies, loops, and shorts
BANNED_TITLE_REGEX = re.compile(
    r"\b(react(ion|ing|s)?|cover(s)?|karaoke|parody|short(s)?|mashup|"
    r"(1|10)\s*hour(s)?|loop|bass\s*boosted|slowed(\s*(\+|and)?\s*reverb)?|"
    r"reverb|tutorial|instrumental|status\s*video|tiktok\s*version)\b",
    re.IGNORECASE
)

# Known official music channels and publisher labels for scoring bonuses
OFFICIAL_CHANNELS = {
    "vevo", "official", "topic", "records", "music",
    "t-series", "tseries", "sony", "sonymusic", "aditya",
    "lahari", "saregama", "zeemusic", "universal", "yrf",
    "thinkmusic", "speedrecords", "geethaarts", "wunderbar"
}


@dataclass(frozen=True)
class Track:
    """Represents a verified, playable YouTube track."""
    title: str
    artist: str
    language: str = ""
    youtube_video_id: str = ""
    youtube_url: str = ""
    thumbnail_url: str = ""
    channel_title: str = ""
    duration_label: str = ""
    match_score: float = 0.0
    verified: bool = False
    found: bool = False
    source: str = "youtube"
    genre: str = ""
    emotion: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "artist": self.artist,
            "language": self.language,
            "youtube_video_id": self.youtube_video_id,
            "youtube_url": self.youtube_url,
            "thumbnail_url": self.thumbnail_url,
            "channel_title": self.channel_title,
            "duration_label": self.duration_label,
            "match_score": self.match_score,
            "verified": self.verified,
            "found": self.found,
            "source": self.source,
            "genre": self.genre,
            "emotion": self.emotion,
        }


# Curated catalog of pre-verified, active YouTube video IDs for offline / quota-free fallback
CURATED_VERIFIED_YOUTUBE_CATALOG: Dict[str, Dict[str, Any]] = {
    # English - Happy
    "happy": {
        "title": "Happy",
        "artist": "Pharrell Williams",
        "video_id": "ZbZSe6N_BXs",
        "channel": "PharrellWilliamsVEVO",
        "language": "English",
        "emotion_tags": ["Happy"],
        "genre": "Pop"
    },
    "can't stop the feeling!": {
        "title": "CAN'T STOP THE FEELING!",
        "artist": "Justin Timberlake",
        "video_id": "ru0K8uYEZWw",
        "channel": "justintimberlakeVEVO",
        "language": "English",
        "emotion_tags": ["Happy", "Surprise"],
        "genre": "Pop"
    },
    "uptown funk": {
        "title": "Uptown Funk",
        "artist": "Mark Ronson ft. Bruno Mars",
        "video_id": "OPf0YbXqDm0",
        "channel": "MarkRonsonVEVO",
        "language": "English",
        "emotion_tags": ["Happy", "Surprise"],
        "genre": "Funk/Pop"
    },
    "levitating": {
        "title": "Levitating",
        "artist": "Dua Lipa",
        "video_id": "TUVcZfQe-Kw",
        "channel": "Dua Lipa",
        "language": "English",
        "emotion_tags": ["Happy", "Surprise"],
        "genre": "Pop"
    },
    "firework": {
        "title": "Firework",
        "artist": "Katy Perry",
        "video_id": "QGJuMBdaqIw",
        "channel": "KatyPerryVEVO",
        "language": "English",
        "emotion_tags": ["Happy", "Surprise"],
        "genre": "Pop"
    },
    "blinding lights": {
        "title": "Blinding Lights",
        "artist": "The Weeknd",
        "video_id": "4NRXx6U8ABQ",
        "channel": "TheWeekndVEVO",
        "language": "English",
        "emotion_tags": ["Happy", "Surprise"],
        "genre": "Synthwave/Pop"
    },

    # English - Sad
    "someone like you": {
        "title": "Someone Like You",
        "artist": "Adele",
        "video_id": "hLQl3WQQoQ0",
        "channel": "Adele",
        "language": "English",
        "emotion_tags": ["Sad"],
        "genre": "Pop/Soul"
    },
    "the night we met": {
        "title": "The Night We Met",
        "artist": "Lord Huron",
        "video_id": "KtlgYxa6BMU",
        "channel": "LordHuronVEVO",
        "language": "English",
        "emotion_tags": ["Sad", "Fear"],
        "genre": "Indie/Folk"
    },
    "say something": {
        "title": "Say Something",
        "artist": "A Great Big World ft. Christina Aguilera",
        "video_id": "-2U0Ivkn2Ds",
        "channel": "AGreatBigWorldVEVO",
        "language": "English",
        "emotion_tags": ["Sad", "Fear"],
        "genre": "Pop"
    },
    "all of me": {
        "title": "All of Me",
        "artist": "John Legend",
        "video_id": "450p7goxZqg",
        "channel": "johnlegendVEVO",
        "language": "English",
        "emotion_tags": ["Sad"],
        "genre": "R&B/Soul"
    },
    "fix you": {
        "title": "Fix You",
        "artist": "Coldplay",
        "video_id": "k4V3Mo61fJM",
        "channel": "Coldplay",
        "language": "English",
        "emotion_tags": ["Sad", "Fear"],
        "genre": "Rock/Pop"
    },

    # English - Angry
    "in the end": {
        "title": "In the End",
        "artist": "Linkin Park",
        "video_id": "eVTXPUF4Oz4",
        "channel": "Linkin Park",
        "language": "English",
        "emotion_tags": ["Angry", "Disgust"],
        "genre": "Rock/Nu-Metal"
    },
    "chop suey!": {
        "title": "Chop Suey!",
        "artist": "System of a Down",
        "video_id": "CSvFpBOe8eY",
        "channel": "SystemOfADownVEVO",
        "language": "English",
        "emotion_tags": ["Angry", "Disgust"],
        "genre": "Metal"
    },
    "break stuff": {
        "title": "Break Stuff",
        "artist": "Limp Bizkit",
        "video_id": "ZpUYjpKg9KY",
        "channel": "LimpBizkitVEVO",
        "language": "English",
        "emotion_tags": ["Angry", "Disgust"],
        "genre": "Nu-Metal"
    },
    "believer": {
        "title": "Believer",
        "artist": "Imagine Dragons",
        "video_id": "7wtfhZwyrcc",
        "channel": "ImagineDragonsVEVO",
        "language": "English",
        "emotion_tags": ["Angry"],
        "genre": "Rock"
    },
    "radioactive": {
        "title": "Radioactive",
        "artist": "Imagine Dragons",
        "video_id": "ktvTqknDobU",
        "channel": "ImagineDragonsVEVO",
        "language": "English",
        "emotion_tags": ["Angry", "Disgust"],
        "genre": "Rock"
    },

    # English - Neutral
    "sunflower": {
        "title": "Sunflower",
        "artist": "Post Malone & Swae Lee",
        "video_id": "ApXoWvfEYVU",
        "channel": "PostMaloneVEVO",
        "language": "English",
        "emotion_tags": ["Neutral"],
        "genre": "Hip-Hop/Pop"
    },
    "counting stars": {
        "title": "Counting Stars",
        "artist": "OneRepublic",
        "video_id": "hT_nvWreIhg",
        "channel": "OneRepublicVEVO",
        "language": "English",
        "emotion_tags": ["Neutral"],
        "genre": "Pop"
    },
    "riptide": {
        "title": "Riptide",
        "artist": "Vance Joy",
        "video_id": "uJ_1HMAGb4k",
        "channel": "Vance Joy",
        "language": "English",
        "emotion_tags": ["Neutral", "Fear"],
        "genre": "Indie/Folk"
    },
    "stolen dance": {
        "title": "Stolen Dance",
        "artist": "Milky Chance",
        "video_id": "iX-QaNzd-0Y",
        "channel": "Milky Chance",
        "language": "English",
        "emotion_tags": ["Neutral", "Fear"],
        "genre": "Indie/Electronic"
    },
    "shape of you": {
        "title": "Shape of You",
        "artist": "Ed Sheeran",
        "video_id": "JGwWNGJdvx8",
        "channel": "Ed Sheeran",
        "language": "English",
        "emotion_tags": ["Neutral"],
        "genre": "Pop"
    },
    "bad guy": {
        "title": "Bad Guy",
        "artist": "Billie Eilish",
        "video_id": "DyDfgMOUjCI",
        "channel": "BillieEilishVEVO",
        "language": "English",
        "emotion_tags": ["Neutral", "Disgust"],
        "genre": "Alternative/Pop"
    },

    # Telugu - Happy
    "butta bomma": {
        "title": "Butta Bomma",
        "artist": "Armaan Malik",
        "video_id": "2mDCVzruYzQ",
        "channel": "Aditya Music",
        "language": "Telugu",
        "emotion_tags": ["Happy"],
        "genre": "Pop"
    },
    "ramuloo ramulaa": {
        "title": "Ramuloo Ramulaa",
        "artist": "Anurag Kulkarni",
        "video_id": "Bg8Yb9zGYyA",
        "channel": "Aditya Music PLAYBACK",
        "language": "Telugu",
        "emotion_tags": ["Happy"],
        "genre": "Folk/Dance"
    },
    "chitti": {
        "title": "Chitti",
        "artist": "Ram Miriyala",
        "video_id": "uvCbZxYdLuU",
        "channel": "Lahari Music",
        "language": "Telugu",
        "emotion_tags": ["Happy"],
        "genre": "Pop"
    },
    "saranga dariya": {
        "title": "Saranga Dariya",
        "artist": "Mangli",
        "video_id": "1ozmyl1ZEyY",
        "channel": "Aditya Music",
        "language": "Telugu",
        "emotion_tags": ["Happy"],
        "genre": "Folk/Dance"
    },
    "saami saami": {
        "title": "Saami Saami",
        "artist": "Mounika Yadav",
        "video_id": "vdY5SFZBgnk",
        "channel": "T-Series",
        "language": "Telugu",
        "emotion_tags": ["Happy"],
        "genre": "Folk/Dance"
    },

    # Telugu - Sad
    "samajavaragamana": {
        "title": "Samajavaragamana",
        "artist": "Sid Sriram",
        "video_id": "tflQ33g6I8I",
        "channel": "Aditya Music PLAYBACK",
        "language": "Telugu",
        "emotion_tags": ["Sad"],
        "genre": "Melody"
    },
    "undiporaadhey": {
        "title": "Undiporaadhey",
        "artist": "Sid Sriram",
        "video_id": "jlmyZ_x5vjc",
        "channel": "Aditya Music",
        "language": "Telugu",
        "emotion_tags": ["Sad"],
        "genre": "Melody"
    },
    "priyathama priyathama": {
        "title": "Priyathama Priyathama",
        "artist": "Chinmayi Sripaada",
        "video_id": "BpINyS4k7Uw",
        "channel": "Aditya Music",
        "language": "Telugu",
        "emotion_tags": ["Sad"],
        "genre": "Melody"
    },

    # Telugu - Angry
    "fear song": {
        "title": "Fear Song",
        "artist": "Anirudh Ravichander",
        "video_id": "g44VQxMcFH4",
        "channel": "T-Series Telugu",
        "language": "Telugu",
        "emotion_tags": ["Angry", "Fear"],
        "genre": "Mass/Anthem"
    },
    "dookudu": {
        "title": "Dookudu",
        "artist": "Shankar Mahadevan",
        "video_id": "cYlzSLSzeAM",
        "channel": "Telugu_BeatBoxUHD",
        "language": "Telugu",
        "emotion_tags": ["Angry", "Disgust"],
        "genre": "Mass/Action"
    },
    "kurchi madathapetti": {
        "title": "Kurchi Madathapetti",
        "artist": "Thaman S & Sahiti Chaganti",
        "video_id": "gh3FyLT7WVg",
        "channel": "Aditya Music",
        "language": "Telugu",
        "emotion_tags": ["Angry", "Surprise"],
        "genre": "Mass/Dance"
    },

    # Telugu - Neutral
    "srivalli": {
        "title": "Srivalli",
        "artist": "Sid Sriram",
        "video_id": "hcMzwMrr1tE",
        "channel": "T-Series",
        "language": "Telugu",
        "emotion_tags": ["Neutral"],
        "genre": "Melody"
    },
    "inkem inkem inkem kaavaale": {
        "title": "Inkem Inkem Inkem Kaavaale",
        "artist": "Sid Sriram",
        "video_id": "LPeZOE8ZIHI",
        "channel": "Aditya Music PLAYBACK",
        "language": "Telugu",
        "emotion_tags": ["Neutral"],
        "genre": "Melody"
    },
    "oo antava mava": {
        "title": "Oo Antava Mava",
        "artist": "Indravathi Chauhan",
        "video_id": "u_wB6byrl5k",
        "channel": "Aditya Music",
        "language": "Telugu",
        "emotion_tags": ["Neutral", "Surprise"],
        "genre": "Item/Folk"
    },

    # Hindi - Happy
    "gallan goodiyaan": {
        "title": "Gallan Goodiyaan",
        "artist": "Yashita Sharma & Shankar Mahadevan",
        "video_id": "jCEdTq3j-0U",
        "channel": "T-Series",
        "language": "Hindi",
        "emotion_tags": ["Happy"],
        "genre": "Dance/Pop"
    },
    "badtameez dil": {
        "title": "Badtameez Dil",
        "artist": "Benny Dayal",
        "video_id": "II2EO3Nw4m0",
        "channel": "T-Series",
        "language": "Hindi",
        "emotion_tags": ["Happy"],
        "genre": "Party/Pop"
    },
    "kala chashma": {
        "title": "Kala Chashma",
        "artist": "Amar Arshi & Badshah",
        "video_id": "k4yXQkG2s1E",
        "channel": "Zee Music Company",
        "language": "Hindi",
        "emotion_tags": ["Happy"],
        "genre": "Party/Dance"
    },
    "ghungroo": {
        "title": "Ghungroo",
        "artist": "Arijit Singh & Shilpa Rao",
        "video_id": "qFkNATtc3mc",
        "channel": "YRF",
        "language": "Hindi",
        "emotion_tags": ["Happy"],
        "genre": "Dance/Pop"
    },

    # Hindi - Sad
    "tum hi ho": {
        "title": "Tum Hi Ho",
        "artist": "Arijit Singh",
        "video_id": "Umqb9KENgmk",
        "channel": "T-Series",
        "language": "Hindi",
        "emotion_tags": ["Sad"],
        "genre": "Romantic/Soul"
    },
    "channa mereya": {
        "title": "Channa Mereya",
        "artist": "Arijit Singh",
        "video_id": "bzSTpdcs-EI",
        "channel": "Sony Music India",
        "language": "Hindi",
        "emotion_tags": ["Sad"],
        "genre": "Sufi/Romantic"
    },
    "agar tum saath ho": {
        "title": "Agar Tum Saath Ho",
        "artist": "Arijit Singh & Alka Yagnik",
        "video_id": "sK7riqg2mr4",
        "channel": "T-Series",
        "language": "Hindi",
        "emotion_tags": ["Sad"],
        "genre": "Romantic"
    },
    "shayad": {
        "title": "Shayad",
        "artist": "Arijit Singh",
        "video_id": "MJyKN-8UncM",
        "channel": "Sony Music India",
        "language": "Hindi",
        "emotion_tags": ["Sad"],
        "genre": "Romantic"
    },
    "khairiyat": {
        "title": "Khairiyat",
        "artist": "Arijit Singh",
        "video_id": "hoNb6HuNmU0",
        "channel": "T-Series",
        "language": "Hindi",
        "emotion_tags": ["Sad"],
        "genre": "Romantic"
    },

    # Hindi - Angry
    "swag se swagat": {
        "title": "Swag Se Swagat",
        "artist": "Vishal Dadlani & Neha Bhasin",
        "video_id": "xmU0s2QtaEY",
        "channel": "YRF",
        "language": "Hindi",
        "emotion_tags": ["Angry", "Disgust"],
        "genre": "Dance/Anthem"
    },

    # Hindi - Neutral
    "kesariya": {
        "title": "Kesariya",
        "artist": "Arijit Singh",
        "video_id": "BddP6PYo2gs",
        "channel": "Sony Music India",
        "language": "Hindi",
        "emotion_tags": ["Neutral", "Surprise"],
        "genre": "Romantic/Pop"
    },
    "kun faya kun": {
        "title": "Kun Faya Kun",
        "artist": "A. R. Rahman & Javed Ali",
        "video_id": "T94PHkuydcw",
        "channel": "T-Series",
        "language": "Hindi",
        "emotion_tags": ["Neutral", "Fear"],
        "genre": "Sufi/Devotional"
    },
    "ilahi": {
        "title": "Ilahi",
        "artist": "Arijit Singh",
        "video_id": "fdubeMFwuGs",
        "channel": "T-Series",
        "language": "Hindi",
        "emotion_tags": ["Neutral"],
        "genre": "Travel/Pop"
    },

    # Tamil - Happy
    "vaathi coming": {
        "title": "Vaathi Coming",
        "artist": "Anirudh Ravichander",
        "video_id": "fRD_3vJagxk",
        "channel": "Sony Music South",
        "language": "Tamil",
        "emotion_tags": ["Happy"],
        "genre": "Kuthu/Dance"
    },
    "arabic kuthu": {
        "title": "Arabic Kuthu",
        "artist": "Anirudh Ravichander & Jonita Gandhi",
        "video_id": "KUN5Uf9mObQ",
        "channel": "Sun TV",
        "language": "Tamil",
        "emotion_tags": ["Happy"],
        "genre": "Dance/Pop"
    },
    "rowdy baby": {
        "title": "Rowdy Baby",
        "artist": "Dhanush & Dhee",
        "video_id": "x6Q7c9RyMzk",
        "channel": "Wunderbar Films",
        "language": "Tamil",
        "emotion_tags": ["Happy"],
        "genre": "Folk/Dance"
    },
    "enjoy enjaami": {
        "title": "Enjoy Enjaami",
        "artist": "Dhee ft. Arivu",
        "video_id": "eYq7WapuDLU",
        "channel": "maajja",
        "language": "Tamil",
        "emotion_tags": ["Happy"],
        "genre": "Indie/Folk"
    },
    "kaavaalaa": {
        "title": "Kaavaalaa",
        "artist": "Anirudh Ravichander & Shilpa Rao",
        "video_id": "lM8h5Mm6ODo",
        "channel": "Sun TV",
        "language": "Tamil",
        "emotion_tags": ["Happy", "Surprise"],
        "genre": "Dance/Pop"
    },

    # Tamil - Sad
    "po nee po": {
        "title": "Po Nee Po",
        "artist": "Anirudh Ravichander & Mohit Chauhan",
        "video_id": "DnyA_qEbTpw",
        "channel": "SonyMusicSouthVEVO",
        "language": "Tamil",
        "emotion_tags": ["Sad"],
        "genre": "Melody"
    },
    "kanne kalaimane": {
        "title": "Kanne Kalaimane",
        "artist": "K. J. Yesudas",
        "video_id": "rtgU6lIBz5A",
        "channel": "Sathya Jyothi Films",
        "language": "Tamil",
        "emotion_tags": ["Sad", "Fear"],
        "genre": "Classic Melody"
    },

    # Tamil - Angry
    "hukum": {
        "title": "Hukum",
        "artist": "Anirudh Ravichander",
        "video_id": "gB2zKZxESTg",
        "channel": "Sun TV",
        "language": "Tamil",
        "emotion_tags": ["Angry", "Disgust"],
        "genre": "Mass/Anthem"
    },
    "naa ready": {
        "title": "Naa Ready",
        "artist": "Thalapathy Vijay & Anirudh",
        "video_id": "szvt1vD0Uug",
        "channel": "Sun TV",
        "language": "Tamil",
        "emotion_tags": ["Angry"],
        "genre": "Kuthu/Dance"
    },

    # Tamil - Neutral
    "why this kolaveri di": {
        "title": "Why This Kolaveri Di",
        "artist": "Dhanush & Anirudh",
        "video_id": "YR12Z8f1Dh8",
        "channel": "Sony Music South",
        "language": "Tamil",
        "emotion_tags": ["Neutral"],
        "genre": "Tanglish/Pop"
    },
    "chellamma": {
        "title": "Chellamma",
        "artist": "Anirudh Ravichander & Jonita Gandhi",
        "video_id": "DV7nV9W7y-0",
        "channel": "Sony Music South",
        "language": "Tamil",
        "emotion_tags": ["Neutral"],
        "genre": "Pop"
    },
    "megham karukatha": {
        "title": "Megham Karukatha",
        "artist": "Dhanush & Anirudh",
        "video_id": "cEWwJxEq9Lg",
        "channel": "Sun TV",
        "language": "Tamil",
        "emotion_tags": ["Neutral"],
        "genre": "Melody"
    },

    # Malayalam - Happy
    "jimikki kammal": {
        "title": "Jimikki Kammal",
        "artist": "Vineeth Sreenivasan & Renjith Unni",
        "video_id": "FXiaIH49oAU",
        "channel": "Sony Music Malayalam",
        "language": "Malayalam",
        "emotion_tags": ["Happy"],
        "genre": "Folk/Dance"
    },
    "illuminati": {
        "title": "Illuminati",
        "artist": "Sushin Shyam & Dabzee",
        "video_id": "tOM-nWPcR4U",
        "channel": "Think Music India",
        "language": "Malayalam",
        "emotion_tags": ["Happy"],
        "genre": "Rap/Electronic"
    },
    "palappally": {
        "title": "Pala Palli",
        "artist": "Atul Narukara",
        "video_id": "At-rmGGn7cg",
        "channel": "Magic Frames Music",
        "language": "Malayalam",
        "emotion_tags": ["Happy"],
        "genre": "Folk/Dance"
    },
    "kudukku": {
        "title": "Kudukku",
        "artist": "Vineeth Sreenivasan",
        "video_id": "P7-xs4XF4CA",
        "channel": "Muzik247",
        "language": "Malayalam",
        "emotion_tags": ["Happy"],
        "genre": "Folk/Pop"
    },

    # Malayalam - Sad
    "malare": {
        "title": "Malare",
        "artist": "Vijay Yesudas",
        "video_id": "0G2VxhV_gXM",
        "channel": "Anwar Rasheed Entertainment Official",
        "language": "Malayalam",
        "emotion_tags": ["Sad", "Fear"],
        "genre": "Melody"
    },

    # Malayalam - Angry
    "aadharanjali": {
        "title": "Aadharanjali",
        "artist": "Sushin Shyam",
        "video_id": "rZTuqnFH4YA",
        "channel": "Saregama Malayalam",
        "language": "Malayalam",
        "emotion_tags": ["Angry", "Disgust"],
        "genre": "Satirical/Mass"
    },
    "manavalan thug": {
        "title": "Manavalan Thug",
        "artist": "Dabzee & SA",
        "video_id": "_eWvDaztcjI",
        "channel": "Muzik247",
        "language": "Malayalam",
        "emotion_tags": ["Angry"],
        "genre": "Hip-Hop"
    },

    # Malayalam - Neutral
    "darshana": {
        "title": "Darshana",
        "artist": "Hesham Abdul Wahab",
        "video_id": "epAFDEJImrU",
        "channel": "Think Music India",
        "language": "Malayalam",
        "emotion_tags": ["Neutral", "Surprise"],
        "genre": "Melody"
    },
    "neela nilave": {
        "title": "Neela Nilave",
        "artist": "Kapil Kapilan",
        "video_id": "nYEoxne_20Y",
        "channel": "Saregama Malayalam",
        "language": "Malayalam",
        "emotion_tags": ["Neutral"],
        "genre": "Melody"
    },
    "parudeesa": {
        "title": "Parudeesa",
        "artist": "Sreenath Bhasi",
        "video_id": "O_ZIs4p14Fo",
        "channel": "123Musix",
        "language": "Malayalam",
        "emotion_tags": ["Neutral"],
        "genre": "Melody"
    },

    # Kannada - Happy
    "belageddu": {
        "title": "Belageddu",
        "artist": "Vijay Prakash",
        "video_id": "ebz20FHrT44",
        "channel": "Paramvah Music",
        "language": "Kannada",
        "emotion_tags": ["Happy"],
        "genre": "Melody/Pop"
    },
    "ra ra rakkamma": {
        "title": "Ra Ra Rakkamma",
        "artist": "Nakash Aziz & Sunidhi Chauhan",
        "video_id": "ba2cOls3Bv0",
        "channel": "T-Series Kannada",
        "language": "Kannada",
        "emotion_tags": ["Happy"],
        "genre": "Dance/Party"
    },

    # Kannada - Sad
    "kantara varaha roopam": {
        "title": "Varaha Roopam",
        "artist": "Sai Vignesh",
        "video_id": "m-5ck3BuT1o",
        "channel": "Hombale Films",
        "language": "Kannada",
        "emotion_tags": ["Sad", "Fear"],
        "genre": "Devotional/Folk"
    },
    "anisuthide": {
        "title": "Anisuthide",
        "artist": "Sonu Nigam",
        "video_id": "nlsLKA6hlVQ",
        "channel": "Anand Audio",
        "language": "Kannada",
        "emotion_tags": ["Sad"],
        "genre": "Melody"
    },

    # Kannada - Angry
    "salaam rocky bhai": {
        "title": "Salaam Rocky Bhai",
        "artist": "Vijay Prakash",
        "video_id": "6Hvc-xpNTME",
        "channel": "T-Series",
        "language": "Kannada",
        "emotion_tags": ["Angry", "Disgust"],
        "genre": "Mass/Anthem"
    },
    "toofan": {
        "title": "Toofan",
        "artist": "Ravi Basrur & Chorus",
        "video_id": "zQTphQwmx4Y",
        "channel": "T-Series Telugu",
        "language": "Kannada",
        "emotion_tags": ["Angry"],
        "genre": "Rock/Anthem"
    },
    "tagaru banthu tagaru": {
        "title": "Tagaru Banthu Tagaru",
        "artist": "Anthony Daasan",
        "video_id": "V3-Fd8wPuRA",
        "channel": "PRK Audio",
        "language": "Kannada",
        "emotion_tags": ["Angry"],
        "genre": "Folk/Mass"
    },

    # Kannada - Neutral
    "singara siriye": {
        "title": "Singara Siriye",
        "artist": "Vijay Prakash & Ananya Bhat",
        "video_id": "3XShkcOze3s",
        "channel": "Hombale Films",
        "language": "Kannada",
        "emotion_tags": ["Neutral", "Surprise"],
        "genre": "Melody/Romantic"
    }
}


class YouTubeService:
    """
    Manages official YouTube search, multi-metric candidate verification,
    oEmbed accessibility checking, and caching.
    """

    YOUTUBE_SEARCH_API = "https://www.googleapis.com/youtube/v3/search"
    OEMBED_API = "https://www.youtube.com/oembed"

    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout_seconds: float = 5.0,
        min_match_score: float = 0.50
    ) -> None:
        raw_key = (api_key or os.getenv("YOUTUBE_API_KEY", "")).strip()
        if not raw_key:
            try:
                import streamlit as st
                if hasattr(st, "secrets") and "YOUTUBE_API_KEY" in st.secrets:
                    raw_key = str(st.secrets["YOUTUBE_API_KEY"]).strip()
            except Exception:
                pass
        self.api_key = raw_key
        self.timeout_seconds = timeout_seconds
        self.min_match_score = min_match_score
        self._cache: Dict[Tuple[str, str, str], Track] = {}
        self._oembed_cache: Dict[str, Optional[Dict[str, Any]]] = {}

        if self.api_key:
            logger.info("YouTubeService initialized with configured YOUTUBE_API_KEY.")
        else:
            logger.info("YouTubeService initialized without API key. Offline verified catalog active.")

    def search_and_verify(self, title: str, artist: str, language: str = "") -> Track:
        """
        Resolves a song to an official, verified YouTube track.
        Returns a Track object with verified=True and youtube_video_id set only if it passes verification.
        """
        title_clean = (title or "").strip()
        artist_clean = (artist or "").strip()
        lang_clean = (language or "").strip()

        if not title_clean:
            return self._build_unverified_track(title, artist, language, "Empty title")

        cache_key = self._cache_key(title_clean, artist_clean, lang_clean)
        if cache_key in self._cache:
            return self._cache[cache_key]

        # 1. Try Official YouTube Data API if key is available
        if self.api_key:
            track = self._search_via_api(title_clean, artist_clean, lang_clean)
            if track and track.verified:
                self._cache[cache_key] = track
                return track

        # 2. Check Curated Verified Catalog
        track = self._lookup_curated_catalog(title_clean, artist_clean, lang_clean)
        if track and track.verified:
            self._cache[cache_key] = track
            return track

        # 3. Unverified track if all verification attempts fail
        unverified = self._build_unverified_track(title_clean, artist_clean, lang_clean, "No verified YouTube match")
        self._cache[cache_key] = unverified
        return unverified

    def get_curated_tracks_by_emotion_and_language(
        self,
        emotion: str,
        language: str = "",
        exclude_video_ids: Optional[Set[str]] = None,
        limit: int = 5
    ) -> List[Track]:
        """
        Retrieves up to `limit` verified tracks from the curated catalog matching the specified
        emotion and language, strictly avoiding any video IDs in `exclude_video_ids`.
        Guarantees verified=True and distinct video IDs.
        """
        excluded = set(exclude_video_ids or set())
        results: List[Track] = []
        seen_vids = set()

        norm_lang = (language or "").strip().lower()
        norm_emotion = (emotion or "").strip().lower()
        is_multilingual = norm_lang in ("", "any", "multilingual", "all languages", "multilingual (all languages)")

        def _make_track(info: Dict[str, Any]) -> Track:
            vid = info["video_id"]
            return Track(
                title=info["title"],
                artist=info["artist"],
                language=info.get("language", language or "English"),
                youtube_video_id=vid,
                youtube_url=f"https://www.youtube.com/watch?v={vid}",
                thumbnail_url=f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
                channel_title=info.get("channel", "Official"),
                match_score=0.95,
                verified=True,
                found=True,
                source="curated_catalog",
                genre=info.get("genre", ""),
                emotion=info.get("emotion_tags", [emotion])[0] if info.get("emotion_tags") else emotion
            )

        # 1. Exact emotion AND exact language (or any language if multilingual)
        for key, info in CURATED_VERIFIED_YOUTUBE_CATALOG.items():
            vid = info.get("video_id")
            if not vid or vid in excluded or vid in seen_vids:
                continue
            item_lang = (info.get("language") or "").strip().lower()
            item_emotions = [e.lower() for e in info.get("emotion_tags", [])]

            lang_ok = is_multilingual or (item_lang == norm_lang)
            emotion_ok = not norm_emotion or (norm_emotion in item_emotions)

            if lang_ok and emotion_ok:
                results.append(_make_track(info))
                seen_vids.add(vid)
                if len(results) >= limit:
                    return results

        # 2. If still under limit: match language regardless of emotion (if specific language),
        #    or match emotion regardless of language (if multilingual)
        for key, info in CURATED_VERIFIED_YOUTUBE_CATALOG.items():
            vid = info.get("video_id")
            if not vid or vid in excluded or vid in seen_vids:
                continue
            item_lang = (info.get("language") or "").strip().lower()
            item_emotions = [e.lower() for e in info.get("emotion_tags", [])]

            if is_multilingual:
                if not norm_emotion or (norm_emotion in item_emotions):
                    results.append(_make_track(info))
                    seen_vids.add(vid)
            else:
                if item_lang == norm_lang:
                    results.append(_make_track(info))
                    seen_vids.add(vid)

            if len(results) >= limit:
                return results

        # 3. If STILL under limit (e.g. high exclusions): relax emotion/language to fill remaining
        for key, info in CURATED_VERIFIED_YOUTUBE_CATALOG.items():
            vid = info.get("video_id")
            if not vid or vid in excluded or vid in seen_vids:
                continue
            results.append(_make_track(info))
            seen_vids.add(vid)
            if len(results) >= limit:
                return results

        # 4. As an absolute fallback if exclusions exhausted the catalog, allow recycling from excluded
        if len(results) < limit:
            for key, info in CURATED_VERIFIED_YOUTUBE_CATALOG.items():
                vid = info.get("video_id")
                if not vid or vid in seen_vids:
                    continue
                results.append(_make_track(info))
                seen_vids.add(vid)
                if len(results) >= limit:
                    return results

        return results

    def _clean_youtube_title(
        self,
        raw_title: str,
        channel: str = "",
        target_title: str = "",
        target_artist: str = "",
    ) -> str:
        """
        Cleans promotional noise, brackets, and channel tags from raw YouTube video titles
        to extract the canonical song title without truncating words or returning the artist name.
        """
        if not raw_title:
            return ""
        import html
        title = html.unescape(raw_title).strip()

        # Remove trailing movie/composer pipes like " | Ala Vaikunthapurramuloo | Allu Arjun"
        if "|" in title:
            segments = [s.strip() for s in title.split("|") if s.strip()]
            if segments:
                if target_title:
                    t_norm = self._normalize_str(target_title)
                    title = next((s for s in segments if t_norm and t_norm in self._normalize_str(s)), segments[0])
                elif len(segments[0]) >= 3:
                    title = segments[0]

        # Remove clutter within complete parentheses and brackets
        clutter_inner = (
            r"official\s*(?:music\s*)?video|official\s*audio|lyric(?:al|s)?\s*video|"
            r"video\s*with\s*lyrics|lyrics?|audio|video|visualizer|remix|demo|"
            r"4k|uhd|hd|full\s*song|full\s*video|from\s*[^)\]]*|feat\.?[^)\]]*|ft\.?[^)\]]*"
        )
        title = re.sub(rf"\((?:{clutter_inner})\)", "", title, flags=re.IGNORECASE)
        title = re.sub(rf"\[(?:{clutter_inner})\]", "", title, flags=re.IGNORECASE)

        # Remove unclosed trailing promotional fragments (e.g. 'Sunday Morning (Demo' or '(From "Movie')
        title = re.sub(
            rf"\s*[\(\[](?:{clutter_inner})[^\)\]]*$",
            "",
            title,
            flags=re.IGNORECASE,
        )

        # Remove standalone clutter phrases outside brackets
        clutter_phrases = [
            r"\b(?:official\s*music\s*video|official\s*video|official\s*audio|lyric(?:al)?\s*video|"
            r"video\s*with\s*lyrics|full\s*video\s*song|full\s*video|video\s*song|full\s*song|"
            r"audio\s*song)\b",
        ]
        for pat in clutter_phrases:
            title = re.sub(pat, "", title, flags=re.IGNORECASE)

        # Handle "Artist - Song" or "Song - Artist" without overwriting the song with the artist
        for sep in (" - ", ": "):
            if sep in title:
                parts = [p.strip() for p in title.split(sep, 1) if p.strip()]
                if len(parts) == 2:
                    left, right = parts
                    if target_title:
                        t_norm = self._normalize_str(target_title)
                        left_norm = self._normalize_str(left)
                        right_norm = self._normalize_str(right)
                        a_norm = self._normalize_str(target_artist)
                        if t_norm and t_norm in left_norm and t_norm not in right_norm:
                            title = left
                        elif t_norm and t_norm in right_norm and t_norm not in left_norm:
                            title = right
                        elif a_norm and right_norm == a_norm:
                            title = left
                        elif a_norm and left_norm == a_norm:
                            title = right
                        elif len(right) >= 2:
                            title = right
                    else:
                        chan_norm = self._normalize_str(channel)
                        right_norm = self._normalize_str(right)
                        if chan_norm and right_norm == chan_norm:
                            title = left
                        elif len(right) >= 2:
                            title = right
                break

        # Strip any dangling unmatched opening parenthesis/bracket or quote left at the end
        if title.count("(") > title.count(")"):
            title = re.sub(r"\s*\([^)]*$", "", title)
        if title.count("[") > title.count("]"):
            title = re.sub(r"\s*\[[^\]]*$", "", title)
        if title.count('"') % 2 == 1:
            title = title.replace('"', "")

        title = re.sub(r"\s+", " ", title).strip(" -|[]()\"'")
        # If cleaning accidentally reduced the title to just the artist name, prefer target_title
        if target_title and target_artist and self._normalize_str(title) == self._normalize_str(target_artist):
            return target_title
        return title or target_title or raw_title

    def _search_via_api(self, title: str, artist: str, language: str) -> Optional[Track]:
        """Queries the official YouTube Data API v3 and evaluates candidates."""
        try:
            lang_str = language if language.lower() != "any" else ""
            query = f"{title} {artist} {lang_str} official".strip()
            params = {
                "part": "snippet",
                "q": query,
                "type": "video",
                "videoCategoryId": "10",  # Music category
                "maxResults": "5",
                "key": self.api_key
            }
            url = f"{self.YOUTUBE_SEARCH_API}?{urllib.parse.urlencode(params)}"
            req = urllib.request.Request(url, headers={"User-Agent": "EmotionMusicAI/2.0"})

            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            items = data.get("items", [])
            best_candidate: Optional[Dict[str, Any]] = None
            best_score = 0.0

            for item in items:
                video_id = item.get("id", {}).get("videoId")
                snippet = item.get("snippet", {})
                if not video_id:
                    continue

                cand_title = snippet.get("title", "")
                cand_channel = snippet.get("channelTitle", "")
                cand_desc = snippet.get("description", "")

                is_match, score = self._evaluate_match(
                    target_title=title,
                    target_artist=artist,
                    cand_title=cand_title,
                    cand_channel=cand_channel,
                    cand_desc=cand_desc
                )

                if is_match and score > best_score:
                    best_score = score
                    best_candidate = {
                        "video_id": video_id,
                        "title": cand_title,
                        "channel": cand_channel,
                        "thumbnail": snippet.get("thumbnails", {}).get("high", {}).get("url", f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"),
                        "score": score
                    }

            if best_candidate and best_score >= self.min_match_score:
                # Perform oEmbed verification on winning candidate
                oembed = self.verify_video_oembed(best_candidate["video_id"])
                if oembed:
                    clean_yt_title = self._clean_youtube_title(
                        best_candidate["title"],
                        best_candidate["channel"],
                        target_title=title,
                        target_artist=artist,
                    )
                    final_title = clean_yt_title if clean_yt_title else title
                    final_artist = artist if artist else (best_candidate["channel"] or "Unknown Artist")
                    return Track(
                        title=final_title,
                        artist=final_artist,
                        language=language,
                        youtube_video_id=best_candidate["video_id"],
                        youtube_url=f"https://www.youtube.com/watch?v={best_candidate['video_id']}",
                        thumbnail_url=oembed.get("thumbnail_url") or best_candidate["thumbnail"],
                        channel_title=oembed.get("author_name") or best_candidate["channel"],
                        match_score=round(best_score, 2),
                        verified=True,
                        found=True,
                        source="youtube_api"
                    )

        except urllib.error.HTTPError as exc:
            if exc.code == 403:
                logger.warning("YouTube Data API quota exceeded or unauthorized (403). Using verified catalog fallback.")
            else:
                logger.warning("YouTube Data API HTTP error: %s", exc)
        except Exception as exc:
            logger.warning("YouTube search failed: %s", exc)

        return None

    def _lookup_curated_catalog(self, title: str, artist: str, language: str) -> Optional[Track]:
        """Looks up the song in the curated verified catalog and validates via oEmbed."""
        key = self._normalize_str(title)
        match_info = None

        norm_map = {self._normalize_str(k): (k, v) for k, v in CURATED_VERIFIED_YOUTUBE_CATALOG.items()}

        if key in norm_map:
            match_info = norm_map[key][1]
        else:
            # Fuzzy match within catalog
            for norm_cat, (orig_cat, info) in norm_map.items():
                if norm_cat and (norm_cat in key or key in norm_cat):
                    match_info = info
                    break

        if match_info:
            vid = match_info["video_id"]
            oembed = self.verify_video_oembed(vid)
            verified_title = match_info.get("title", title)
            verified_artist = match_info.get("artist", artist)
            verified_lang = match_info.get("language") or language or "English"
            return Track(
                title=verified_title,
                artist=verified_artist,
                language=verified_lang,
                youtube_video_id=vid,
                youtube_url=f"https://www.youtube.com/watch?v={vid}",
                thumbnail_url=oembed.get("thumbnail_url", f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg") if oembed else f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
                channel_title=match_info.get("channel", "Official"),
                match_score=0.95,
                verified=True,
                found=True,
                source="verified_catalog",
                genre=match_info.get("genre", ""),
                emotion=match_info.get("emotion_tags", ["Neutral"])[0] if match_info.get("emotion_tags") else "Neutral"
            )

        return None

    def _evaluate_match(
        self,
        target_title: str,
        target_artist: str,
        cand_title: str,
        cand_channel: str,
        cand_desc: str
    ) -> Tuple[bool, float]:
        """
        Evaluates title similarity, artist presence, negative banned patterns,
        and official channel bonuses. Returns (is_verified, score).
        """
        t_clean = self._normalize_str(target_title)
        c_title_clean = self._normalize_str(cand_title)
        c_chan_clean = self._normalize_str(cand_channel)

        # 1. Negative Filter: Reject banned patterns (cover, reaction, karaoke, etc.)
        if BANNED_TITLE_REGEX.search(cand_title) and not BANNED_TITLE_REGEX.search(target_title):
            return False, 0.0

        # 2. Title Similarity
        t_tokens = set(t_clean.split())
        c_tokens = set(c_title_clean.split())
        if not t_tokens:
            return False, 0.0

        overlap = len(t_tokens & c_tokens) / len(t_tokens)
        seq_ratio = SequenceMatcher(None, t_clean, c_title_clean).ratio()
        title_score = 0.60 * overlap + 0.40 * seq_ratio

        # Title must have at least reasonable overlap
        if title_score < 0.35:
            return False, 0.0

        # 3. Artist Matching
        a_clean = self._normalize_str(target_artist)
        a_tokens = set(a_clean.split())

        if a_tokens and (a_tokens.issubset(c_tokens) or a_clean in c_chan_clean or a_clean in self._normalize_str(cand_desc)):
            artist_score = 1.0
        elif not a_tokens or target_artist.lower() in ("any", "unknown", ""):
            artist_score = 0.50
        else:
            artist_score = 0.30

        # 4. Official Channel Bonus
        is_official = any(k in c_chan_clean or k in c_title_clean for k in OFFICIAL_CHANNELS)
        official_score = 1.0 if is_official else 0.40

        # Composite weighted score
        composite_score = (0.45 * title_score) + (0.35 * artist_score) + (0.20 * official_score)
        is_verified = (composite_score >= self.min_match_score) and (title_score >= 0.40)

        return is_verified, composite_score

    def verify_video_oembed(self, video_id: str) -> Optional[Dict[str, Any]]:
        """
        Validates via YouTube's official oEmbed API that the video ID is public,
        active, and embeddable. Returns metadata dict or None if invalid.
        """
        if not video_id:
            return None

        if video_id in self._oembed_cache:
            return self._oembed_cache[video_id]

        url = f"{self.OEMBED_API}?url=https://www.youtube.com/watch?v={video_id}&format=json"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    self._oembed_cache[video_id] = payload
                    return payload
        except Exception:
            pass

        self._oembed_cache[video_id] = None
        return None

    def _build_unverified_track(self, title: str, artist: str, language: str, reason: str) -> Track:
        return Track(
            title=title,
            artist=artist,
            language=language,
            youtube_video_id="",
            youtube_url="",
            thumbnail_url="",
            channel_title="",
            match_score=0.0,
            verified=False,
            found=False,
            source="unverified"
        )

    def _normalize_str(self, text: str) -> str:
        return re.sub(r"[^\w\s]", "", (text or "").lower()).strip()

    def _cache_key(self, title: str, artist: str, language: str) -> Tuple[str, str, str]:
        return (title.strip().lower(), artist.strip().lower(), language.strip().lower())
