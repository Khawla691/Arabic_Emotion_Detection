"""Façade de compatibilité réexportant les utilitaires modulaires de web_app/utils."""

from utils.model_loader import MODELS_DIR, WebModelBundle, get_model_bundle
from utils.prediction import (
    MODEL_CHOICES,
    MODEL_CHOICE_BOTH,
    MODEL_CHOICE_EMOTIONS,
    MODEL_CHOICE_SENTIMENT,
    predict_tweet,
)
from utils.preprocessing import (
    BASE_MODEL_NAME,
    EMOTION_COLORS,
    EMOTION_LABELS_FR,
    EXAMPLE_TWEETS,
    MAX_LENGTH,
    TweetPreprocessor,
    compute_arabic_ratio,
)
from utils.voice import transcribe_wav_bytes

__all__ = [
    "BASE_MODEL_NAME",
    "EMOTION_COLORS",
    "EMOTION_LABELS_FR",
    "EXAMPLE_TWEETS",
    "MAX_LENGTH",
    "MODELS_DIR",
    "MODEL_CHOICES",
    "MODEL_CHOICE_BOTH",
    "MODEL_CHOICE_EMOTIONS",
    "MODEL_CHOICE_SENTIMENT",
    "TweetPreprocessor",
    "WebModelBundle",
    "compute_arabic_ratio",
    "get_model_bundle",
    "predict_tweet",
    "transcribe_wav_bytes",
]
