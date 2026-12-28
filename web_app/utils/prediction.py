from typing import Any, Dict, List

import numpy as np
import torch

from utils.model_loader import WebModelBundle
from utils.preprocessing import (
    EMOTION_COLORS,
    EMOTION_LABELS_FR,
    MAX_LENGTH,
    compute_arabic_ratio,
)

MODEL_CHOICE_BOTH = "Les deux modèles (Émotions + Sentiment)"
MODEL_CHOICE_EMOTIONS = "Modèle 1 : Émotions (multi-label)"
MODEL_CHOICE_SENTIMENT = "Modèle 2 : Sentiment (binaire)"

MODEL_CHOICES = [
    MODEL_CHOICE_BOTH,
    MODEL_CHOICE_EMOTIONS,
    MODEL_CHOICE_SENTIMENT,
]


def predict_tweet(
    bundle: WebModelBundle,
    raw_tweet: str,
    model_choice: str = MODEL_CHOICE_BOTH,
    threshold_factor: float = 1.0,
) -> Dict[str, Any]:
    """Exécute le prétraitement et l'inférence selon le modèle choisi."""
    cleaned = bundle.preprocessor.preprocess(raw_tweet)
    encoded = bundle.tokenizer(
        cleaned,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    encoded = {k: v.to("cpu") for k, v in encoded.items()}

    run_emotions = model_choice in (MODEL_CHOICE_BOTH, MODEL_CHOICE_EMOTIONS)
    run_sentiment = model_choice in (MODEL_CHOICE_BOTH, MODEL_CHOICE_SENTIMENT)

    emotion_items: List[Dict[str, Any]] = []
    detected_items: List[Dict[str, Any]] = []
    sentiment_label = None
    sentiment_text = None
    sentiment_probs = None
    sentiment_confidence_pct = None

    with torch.no_grad():
        if run_emotions:
            emo_logits = bundle.model_emotions(**encoded).logits
            emo_probs = torch.sigmoid(emo_logits).squeeze(0).cpu().numpy()
            adjusted_thresholds = np.clip(bundle.thresholds * threshold_factor, 0.01, 0.99)

            for idx, key in enumerate(bundle.emotions):
                prob = float(emo_probs[idx])
                thresh = float(adjusted_thresholds[idx])
                base_thresh = float(bundle.thresholds[idx])
                emotion_items.append(
                    {
                        "key": key,
                        "label_fr": EMOTION_LABELS_FR.get(key, key),
                        "color": EMOTION_COLORS.get(key, "#2D5A47"),
                        "prob": prob,
                        "prob_pct": prob * 100.0,
                        "threshold": thresh,
                        "threshold_pct": thresh * 100.0,
                        "base_threshold": base_thresh,
                        "detected": bool(prob >= thresh),
                    }
                )

            emotion_items.sort(key=lambda item: item["prob"], reverse=True)
            detected_items = [item for item in emotion_items if item["detected"]]

        if run_sentiment:
            sent_logits = bundle.model_sentiment(**encoded).logits
            sent_probs_arr = torch.softmax(sent_logits, dim=-1).squeeze(0).cpu().numpy()
            sentiment_label = int(torch.argmax(sent_logits, dim=-1).item())
            sentiment_text = "Positif" if sentiment_label == 1 else "Négatif"
            sentiment_probs = {
                "Négatif": float(sent_probs_arr[0]) * 100.0,
                "Positif": float(sent_probs_arr[1]) * 100.0,
            }
            sentiment_confidence_pct = float(sent_probs_arr[sentiment_label]) * 100.0

    return {
        "raw_tweet": raw_tweet,
        "cleaned_text": cleaned,
        "token_count": int(encoded["attention_mask"].sum().item()),
        "arabic_ratio": compute_arabic_ratio(raw_tweet),
        "model_choice": model_choice,
        "threshold_factor": threshold_factor,
        "emotions": emotion_items,
        "detected_emotions": detected_items,
        "sentiment_label": sentiment_label,
        "sentiment_text": sentiment_text,
        "sentiment_probs": sentiment_probs,
        "sentiment_confidence_pct": sentiment_confidence_pct,
    }
