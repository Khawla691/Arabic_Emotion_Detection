import re
from typing import Dict, List, Optional, Tuple

from arabert.preprocess import ArabertPreprocessor
from arabic_emojipedia.emoji_description import emoji_df

BASE_MODEL_NAME = "aubmindlab/bert-base-arabertv02-twitter"
MAX_LENGTH = 64

EMOTION_LABELS_FR: Dict[str, str] = {
    "anger": "Colère",
    "anticipation": "Anticipation",
    "disgust": "Dégoût",
    "fear": "Peur",
    "joy": "Joie",
    "love": "Amour",
    "optimism": "Optimisme",
    "pessimism": "Pessimisme",
    "sadness": "Tristesse",
    "surprise": "Surprise",
    "trust": "Confiance",
}

# Palette naturelle sans bleu (vert profond, sauge, terracotta, ocre, olive, bois de rose, taupe)
EMOTION_COLORS: Dict[str, str] = {
    "anger": "#B85D3E",        # Terracotta intense
    "anticipation": "#C28538", # Ocre doré
    "disgust": "#6B7F46",      # Olive foncé
    "fear": "#7E5A68",         # Prune sobre
    "joy": "#D49A45",          # Ambre doux
    "love": "#A65D57",         # Bois de rose
    "optimism": "#52796F",     # Vert sauge foncé
    "pessimism": "#6E6A63",    # Taupe minéral
    "sadness": "#4A6B5D",      # Vert pin grisé
    "surprise": "#C46D4E",     # Terracotta clair
    "trust": "#2D5A47",        # Vert profond
}

EXAMPLE_TWEETS: List[Tuple[str, str]] = [
    ("Joie", "الحمد لله اليوم من أسعد أيام حياتي، فرحان جداً بهذا النجاح الرائع 🎉😊❤️"),
    ("Peur", "والله خايف جداً من الامتحان غداً قلبي يدق بسرعة والقلق ذابحني 😰😨"),
    ("Colère", "شيء مستفز ومقرف للغاية! خدمة سيئة جداً ومستوى لا يطاق أبداً 😡🤬"),
    ("Tristesse", "أشعر بحزن عميق ووحدة شديدة اليوم، دموعي لا تتوقف وفقدت الأمل 😢💔"),
    ("Darija / Mixte", "كنضحك قدام الناس وكنقول راني مزيان ولكن فالقلب كاين وجع وخوف 😊💔"),
]


def _build_emoji_replacer() -> Tuple[Optional[re.Pattern], Dict[str, str]]:
    """Construit une regex compilée et un dictionnaire à partir d'arabic_emojipedia."""
    emoji_map: Dict[str, str] = {}
    for em, desc in zip(emoji_df["emoji"], emoji_df["text"]):
        if isinstance(em, str) and isinstance(desc, str) and em:
            clean_desc = desc.strip()
            emoji_map[em] = clean_desc
            stripped = em.replace("\ufe0f", "")
            if stripped and stripped not in emoji_map:
                emoji_map[stripped] = clean_desc

    if not emoji_map:
        return None, emoji_map

    sorted_emojis = sorted(emoji_map.keys(), key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(e) for e in sorted_emojis))
    return pattern, emoji_map


class TweetPreprocessor:
    """Pipeline de prétraitement identique à l'entraînement AraBERTv02-Twitter."""

    DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
    ALIF_RE = re.compile(r"[أإآٱ]")
    REPEATED_CHARS_RE = re.compile(r"(.)\1{2,}", re.DOTALL)
    WHITESPACE_RE = re.compile(r"\s+")

    def __init__(self):
        self.arabert = ArabertPreprocessor(
            model_name=BASE_MODEL_NAME,
            keep_emojis=True,
        )
        self.emoji_pattern, self.emoji_map = _build_emoji_replacer()

    def preprocess_steps(self, text: str) -> Dict[str, str]:
        """Exécute le prétraitement exact étape par étape pour l'inspection pédagogique."""
        original = text

        # 1. Prétraitement AraBERT en conservant les emojis
        after_arabert = self.arabert.preprocess(original)

        # 2. Remplacement des emojis par leur description textuelle arabe (arabic_emojipedia)
        if self.emoji_pattern is not None:
            after_emojis = self.emoji_pattern.sub(
                lambda m: f" {self.emoji_map[m.group(0)]} ",
                after_arabert,
            )
        else:
            after_emojis = after_arabert

        # 3. Suppression des '#' et '_' issus des hashtags
        after_hashtags = after_emojis.replace("#", " ").replace("_", " ")

        # 4. Normalisation orthographique de l'arabe (diacritiques, alif, ى -> ي, lettres répétées)
        after_diacritics = self.DIACRITICS_RE.sub("", after_hashtags)
        after_alif_ya = self.ALIF_RE.sub("ا", after_diacritics).replace("ى", "ي")
        after_repetition = self.REPEATED_CHARS_RE.sub(r"\1\1", after_alif_ya)

        # 5. Nettoyage des espaces multiples -> Tweet_Clean final
        tweet_clean = self.WHITESPACE_RE.sub(" ", after_repetition).strip()

        return {
            "original": original,
            "after_arabert": after_arabert,
            "after_emojis": after_emojis,
            "after_hashtags": after_hashtags,
            "after_normalization": after_repetition,
            "Tweet_Clean": tweet_clean,
        }

    def preprocess(self, text: str) -> str:
        """Retourne le texte final nettoyé (Tweet_Clean) pour l'inférence."""
        return self.preprocess_steps(text)["Tweet_Clean"]


def compute_arabic_ratio(text: str) -> float:
    """Calcule la proportion de lettres arabes parmi les caractères alphabétiques."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    arabic_letters = sum(1 for ch in letters if "\u0600" <= ch <= "\u06FF")
    return arabic_letters / len(letters)


def get_sample_emoji_descriptions(emojis: Optional[List[str]] = None) -> List[Dict[str, str]]:
    """Retourne des exemples réels de conversion d'emojis issus d'arabic_emojipedia."""
    targets = emojis or ["😊", "❤️", "😢", "😡", "😰", "🎉"]
    lookup: Dict[str, str] = {}
    for em, desc in zip(emoji_df["emoji"], emoji_df["text"]):
        if isinstance(em, str) and isinstance(desc, str):
            lookup.setdefault(em, desc.strip())

    examples = []
    for em in targets:
        desc = lookup.get(em) or lookup.get(em.replace("\ufe0f", ""))
        if desc:
            examples.append({"emoji": em, "description": desc})
    return examples
