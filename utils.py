"""
Utility helper module for Emotion Music Recommendation.
Provides logging setup and asset directory management.
"""

import os
import logging


def setup_logging(level: int = logging.INFO) -> None:
    """Configures application-wide logging format."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )


def ensure_assets_directory(assets_path: str = "assets") -> str:
    """
    Ensures that the assets directory exists.

    Args:
        assets_path (str): Path to assets folder.

    Returns:
        str: Absolute path to assets folder.
    """
    abs_path = os.path.abspath(assets_path)
    os.makedirs(abs_path, exist_ok=True)
    return abs_path

