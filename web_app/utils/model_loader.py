import json
from pathlib import Path

import numpy as np
import streamlit as st
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from utils.preprocessing import TweetPreprocessor

WEB_APP_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = WEB_APP_DIR.parent
MODELS_DIR = PROJECT_ROOT / "models"


class WebModelBundle:
    """Conteneur en lecture seule des modèles AraBERT, du tokenizer et des seuils."""

    def __init__(self, models_dir: Path = MODELS_DIR):
        if not models_dir.exists():
            raise FileNotFoundError(f"Dossier modèles introuvable : {models_dir}")

        emotions_file = models_dir / "emotions.json"
        thresholds_file = models_dir / "seuils.npy"
        tokenizer_dir = models_dir / "tokenizer"
        emo_model_dir = models_dir / "model2_emotions"
        sent_model_dir = models_dir / "model_sentiment"

        for required in (emotions_file, thresholds_file, tokenizer_dir, emo_model_dir, sent_model_dir):
            if not required.exists():
                raise FileNotFoundError(f"Ressource modèle manquante : {required}")

        with open(emotions_file, "r", encoding="utf-8") as f:
            self.emotions = json.load(f)

        self.thresholds = np.load(thresholds_file).astype(np.float32)
        if len(self.emotions) != len(self.thresholds):
            raise ValueError(
                f"Incohérence : {len(self.emotions)} émotions dans emotions.json "
                f"mais {len(self.thresholds)} seuils dans seuils.npy."
            )

        self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))

        # Les poids sont enregistrés en float16 : conversion .float() pour l'inférence CPU.
        self.model_emotions = (
            AutoModelForSequenceClassification.from_pretrained(str(emo_model_dir))
            .to("cpu")
            .float()
            .eval()
        )
        self.model_sentiment = (
            AutoModelForSequenceClassification.from_pretrained(str(sent_model_dir))
            .to("cpu")
            .float()
            .eval()
        )

        self.preprocessor = TweetPreprocessor()


@st.cache_resource(show_spinner="Chargement des modèles AraBERT en lecture seule...")
def get_model_bundle() -> WebModelBundle:
    """Charge et met en cache les modèles pour éviter tout rechargement entre interactions."""
    return WebModelBundle(MODELS_DIR)
