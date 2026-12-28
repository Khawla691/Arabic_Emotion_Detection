import csv
import json
import re
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
import speech_recognition as sr
import torch
from arabert.preprocess import ArabertPreprocessor
from arabic_emojipedia.emoji_description import emoji_df
from PySide6.QtCore import QSize, Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QKeySequence, QPainter, QPen, QPixmap, QShortcut, QTextOption
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
BASE_MODEL_NAME = "aubmindlab/bert-base-arabertv02-twitter"
MAX_LENGTH = 64
TOP_K_EMOTIONS = 6
SAMPLE_RATE = 16000
CHANNELS = 1

EMOTION_LABELS_FR = {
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

EMOTION_COLORS = {
    "anger": "#dc2626",
    "anticipation": "#ea580c",
    "disgust": "#65a30d",
    "fear": "#7c3aed",
    "joy": "#d97706",
    "love": "#ec4899",
    "optimism": "#10b981",
    "pessimism": "#475569",
    "sadness": "#2563eb",
    "surprise": "#0891b2",
    "trust": "#0d9488",
}

EXAMPLE_TWEETS = [
    ("Joie", "الحمد لله اليوم من أسعد أيام حياتي، فرحان جداً بهذا النجاح الرائع 🎉😊❤️"),
    ("Peur", "والله خايف جداً من الامتحان غداً قلبي يدق بسرعة والقلق ذابحني 😰😨"),
    ("Colère", "شيء مستفز ومقرف للغاية! خدمة سيئة جداً ومستوى لا يطاق أبداً 😡🤬"),
    ("Tristesse", "أشعر بحزن عميق ووحدة شديدة اليوم، دموعي لا تتوقف وفقدت الأمل 😢💔"),
    ("Cas difficile", "أضحك قدام الناس وأقول أنا بخير لكن في قلبي وجع وخوف من المستقبل 😊💔"),
]

MODEL_METRICS_ROWS = [
    ("Macro-F1", "0,631", "0,905"),
    ("Micro-F1", "0,701", "0,905"),
    ("Jaccard", "0,575", "—"),
    ("Hamming loss", "0,140", "—"),
]


def _build_emoji_replacer():
    """Build a compiled regex and lookup table from arabic_emojipedia."""
    emoji_map = {}
    for em, desc in zip(emoji_df["emoji"], emoji_df["text"]):
        if isinstance(em, str) and isinstance(desc, str) and em:
            emoji_map[em] = desc.strip()
            stripped = em.replace("\ufe0f", "")
            if stripped and stripped not in emoji_map:
                emoji_map[stripped] = desc.strip()

    if not emoji_map:
        return None, emoji_map

    sorted_emojis = sorted(emoji_map.keys(), key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(e) for e in sorted_emojis))
    return pattern, emoji_map


class TweetPreprocessor:
    """Preprocessing pipeline matching AraBERTv02-Twitter + arabic_emojipedia + Arabic normalization."""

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

    def preprocess(self, text: str) -> str:
        # 1. AraBERT preprocessing (preserving emojis)
        text = self.arabert.preprocess(text)

        # 2. Replace emojis with their Arabic description (arabic_emojipedia)
        if self.emoji_pattern is not None:
            text = self.emoji_pattern.sub(
                lambda m: f" {self.emoji_map[m.group(0)]} ",
                text,
            )

        # 3. Remove '#' and '_'
        text = text.replace("#", " ").replace("_", " ")

        # 4. Arabic normalization: diacritics, alif, ى -> ي, repeated letters
        text = self.DIACRITICS_RE.sub("", text)
        text = self.ALIF_RE.sub("ا", text)
        text = text.replace("ى", "ي")
        text = self.REPEATED_CHARS_RE.sub(r"\1\1", text)

        # 5. Clean extra spaces
        return self.WHITESPACE_RE.sub(" ", text).strip()


class ModelBundle:
    """Holds the tokenizer, CPU float32 models, thresholds, emotion labels, and preprocessor."""

    def __init__(self):
        with open(MODELS_DIR / "emotions.json", "r", encoding="utf-8") as f:
            self.emotions = json.load(f)

        self.thresholds = np.load(MODELS_DIR / "seuils.npy").astype(np.float32)
        if len(self.emotions) != len(self.thresholds):
            raise ValueError(
                f"Incohérence : {len(self.emotions)} émotions dans emotions.json "
                f"mais {len(self.thresholds)} seuils dans seuils.npy."
            )

        self.tokenizer = AutoTokenizer.from_pretrained(str(MODELS_DIR / "tokenizer"))

        # Models were saved in float16: cast to float32 (.float()) for CPU inference.
        self.model_emotions = (
            AutoModelForSequenceClassification.from_pretrained(
                str(MODELS_DIR / "model2_emotions")
            )
            .to("cpu")
            .float()
            .eval()
        )
        self.model_sentiment = (
            AutoModelForSequenceClassification.from_pretrained(
                str(MODELS_DIR / "model_sentiment")
            )
            .to("cpu")
            .float()
            .eval()
        )

        self.preprocessor = TweetPreprocessor()

    def predict(self, raw_tweet: str) -> dict:
        cleaned = self.preprocessor.preprocess(raw_tweet)
        encoded = self.tokenizer(
            cleaned,
            max_length=MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        encoded = {k: v.to("cpu") for k, v in encoded.items()}

        with torch.no_grad():
            emo_logits = self.model_emotions(**encoded).logits
            emo_probs = torch.sigmoid(emo_logits).squeeze(0).cpu().numpy()

            sent_logits = self.model_sentiment(**encoded).logits
            sent_label = int(torch.argmax(sent_logits, dim=-1).item())

        detected = [
            name
            for name, prob, thresh in zip(self.emotions, emo_probs, self.thresholds)
            if prob >= thresh
        ]

        top_indices = np.argsort(emo_probs)[::-1][:TOP_K_EMOTIONS]
        top_emotions = [
            {
                "key": self.emotions[idx],
                "prob": float(emo_probs[idx]),
                "threshold": float(self.thresholds[idx]),
                "detected": bool(emo_probs[idx] >= self.thresholds[idx]),
            }
            for idx in top_indices
        ]

        return {
            "raw_tweet": raw_tweet,
            "cleaned_text": cleaned,
            "sentiment_label": sent_label,
            "detected_emotions": detected,
            "top_emotions": top_emotions,
        }


class ModelLoaderThread(QThread):
    """Loads models asynchronously so the startup loading screen stays responsive."""

    loaded = Signal(object)
    failed = Signal(str)

    def run(self):
        try:
            bundle = ModelBundle()
            self.loaded.emit(bundle)
        except Exception as exc:
            self.failed.emit(str(exc))


class InferenceThread(QThread):
    """Runs CPU inference off the UI thread."""

    finished_prediction = Signal(dict)
    failed = Signal(str)

    def __init__(self, bundle: ModelBundle, tweet_text: str):
        super().__init__()
        self.bundle = bundle
        self.tweet_text = tweet_text

    def run(self):
        try:
            result = self.bundle.predict(self.tweet_text)
            self.finished_prediction.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class VoiceInputThread(QThread):
    """Records mono 16 kHz audio via sounddevice and transcribes via SpeechRecognition."""

    transcribing = Signal()
    recognized = Signal(str)
    failed = Signal(str)

    def __init__(self, language: str):
        super().__init__()
        self.language = language
        self._stop_event = threading.Event()

    def stop_recording(self):
        self._stop_event.set()

    def run(self):
        chunks = []
        try:
            sd.query_devices(kind="input")
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="int16",
                blocksize=1024,
            ) as stream:
                while not self._stop_event.is_set():
                    data, _ = stream.read(1024)
                    chunks.append(data.copy())
        except (sd.PortAudioError, OSError, ValueError):
            self.failed.emit(
                "Microphone introuvable ou inaccessible. Vérifiez qu'un micro est branché et autorisé."
            )
            return
        except Exception as exc:
            self.failed.emit(f"Erreur d'enregistrement audio : {exc}")
            return

        if not chunks:
            self.failed.emit("Aucune parole comprise (enregistrement vide).")
            return

        audio_np = np.concatenate(chunks, axis=0)
        if audio_np.size == 0:
            self.failed.emit("Aucune parole comprise (enregistrement vide).")
            return

        self.transcribing.emit()
        audio_data = sr.AudioData(audio_np.tobytes(), SAMPLE_RATE, 2)
        recognizer = sr.Recognizer()

        try:
            text = recognizer.recognize_google(audio_data, language=self.language).strip()
        except sr.UnknownValueError:
            self.failed.emit(
                "Aucune parole comprise. Veuillez parler distinctement et réessayer."
            )
            return
        except sr.RequestError:
            self.failed.emit(
                "Pas de connexion Internet : impossible de contacter le service de reconnaissance vocale."
            )
            return
        except Exception as exc:
            self.failed.emit(f"Erreur lors de la transcription vocale : {exc}")
            return

        if not text:
            self.failed.emit("Aucune parole comprise. Veuillez réessayer.")
            return

        self.recognized.emit(text)


def _create_mic_icon(color_hex: str = "#1e293b") -> QIcon:
    """Draws a crisp vector microphone icon."""
    pixmap = QPixmap(48, 48)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)

    color = QColor(color_hex)
    pen = QPen(color, 3.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(color)
    painter.drawRoundedRect(18, 6, 12, 20, 6, 6)

    painter.setBrush(Qt.NoBrush)
    painter.drawArc(12, 13, 24, 20, 180 * 16, 180 * 16)
    painter.drawLine(24, 33, 24, 41)
    painter.drawLine(16, 41, 32, 41)
    painter.end()
    return QIcon(pixmap)


def _create_nav_icon(kind: str, color_hex: str) -> QIcon:
    """Draws crisp vector sidebar icons for each navigation page."""
    pixmap = QPixmap(48, 48)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)

    pen = QPen(QColor(color_hex), 3.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)

    if kind == "analyze":
        painter.drawEllipse(10, 10, 20, 20)
        painter.drawLine(27, 27, 38, 38)
    elif kind == "file":
        painter.drawRoundedRect(12, 7, 24, 34, 4, 4)
        painter.drawLine(18, 17, 30, 17)
        painter.drawLine(18, 24, 30, 24)
        painter.drawLine(18, 31, 26, 31)
    elif kind == "results":
        painter.drawLine(9, 38, 39, 38)
        painter.drawRect(12, 24, 6, 14)
        painter.drawRect(21, 14, 6, 24)
        painter.drawRect(30, 19, 6, 19)
    elif kind == "history":
        painter.drawEllipse(9, 9, 30, 30)
        painter.drawLine(24, 15, 24, 25)
        painter.drawLine(24, 25, 31, 29)
    elif kind == "about":
        painter.drawEllipse(9, 9, 30, 30)
        painter.drawLine(24, 22, 24, 33)
        painter.setBrush(QColor(color_hex))
        painter.drawEllipse(22, 14, 4, 4)

    painter.end()
    return QIcon(pixmap)


class EmotionBarWidget(QWidget):
    """Draws a color-coded probability bar [0..1] with a black vertical threshold marker."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._prob = 0.0
        self._threshold = 0.5
        self._detected = False
        self._color = QColor("#2563eb")
        self._track_color = QColor("#e2e8f0")
        self._thresh_color = QColor("#000000")
        self.setMinimumHeight(24)
        self.setMinimumWidth(200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_theme_colors(self, dark_mode: bool):
        self._track_color = QColor("#334155") if dark_mode else QColor("#e2e8f0")
        self._thresh_color = QColor("#f8fafc") if dark_mode else QColor("#000000")
        self.update()

    def set_values(self, prob: float, threshold: float, detected: bool, color_hex: str):
        self._prob = max(0.0, min(1.0, prob))
        self._threshold = max(0.0, min(1.0, threshold))
        self._detected = detected
        self._color = QColor(color_hex)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w = self.width()
        h = self.height()
        v_pad = 4
        bar_rect_h = max(8, h - 2 * v_pad)
        bar_y = v_pad

        # Track background
        painter.setPen(Qt.NoPen)
        painter.setBrush(self._track_color)
        painter.drawRoundedRect(0, bar_y, w, bar_rect_h, 5, 5)

        # Probability fill with emotion-specific color
        fill_w = int(round(self._prob * w))
        if fill_w > 0:
            fill_color = QColor(self._color)
            if not self._detected:
                fill_color.setAlpha(115)
            painter.setBrush(fill_color)
            painter.drawRoundedRect(0, bar_y, fill_w, bar_rect_h, 5, 5)

        # Vertical threshold marker
        thresh_x = int(round(self._threshold * (w - 2))) + 1
        pen = QPen(self._thresh_color, 2.5)
        painter.setPen(pen)
        painter.drawLine(thresh_x, 1, thresh_x, h - 1)

        painter.end()


class EmotionRowWidget(QWidget):
    """Displays one French emotion label, its color-coded probability bar, and values."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._dark_mode = False
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(12)

        self.name_label = QLabel("-")
        self.name_label.setFixedWidth(128)
        self.name_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        self.bar = EmotionBarWidget()

        self.score_label = QLabel("0.0 % (seuil : 0 %)")
        self.score_label.setFixedWidth(148)
        self.score_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.score_label.setObjectName("mutedText")

        layout.addWidget(self.name_label)
        layout.addWidget(self.bar, 1)
        layout.addWidget(self.score_label)

    def set_theme(self, dark_mode: bool):
        self._dark_mode = dark_mode
        self.bar.set_theme_colors(dark_mode)

    def update_row(
        self,
        label_fr: str,
        color_hex: str,
        prob: float,
        threshold: float,
        detected: bool,
    ):
        status_prefix = "● " if detected else "○ "
        self.name_label.setText(f"{status_prefix}{label_fr}")
        weight = "700" if detected else "500"
        inactive_color = "#94a3b8" if self._dark_mode else "#475569"
        text_color = color_hex if detected else inactive_color
        self.name_label.setStyleSheet(
            f"font-weight: {weight}; color: {text_color}; font-size: 13px;"
        )

        self.bar.set_values(prob, threshold, detected, color_hex)
        self.score_label.setText(f"{prob * 100:.1f} % (seuil : {threshold * 100:.0f} %)")


class CollapsibleSection(QFrame):
    """Collapsible card section for displaying preprocessed text."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self._title = title
        self._expanded = False
        self.setObjectName("card")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(8)

        self.toggle_btn = QPushButton(f"▸  {self._title}")
        self.toggle_btn.setObjectName("collapsibleToggle")
        self.toggle_btn.setCursor(Qt.PointingHandCursor)
        self.toggle_btn.clicked.connect(self._toggle)
        layout.addWidget(self.toggle_btn)

        self.content_widget = QWidget()
        self.content_layout = QVBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(4, 0, 4, 2)
        self.content_widget.setVisible(False)
        layout.addWidget(self.content_widget)

    def _toggle(self):
        self._expanded = not self._expanded
        self.content_widget.setVisible(self._expanded)
        arrow = "▾" if self._expanded else "▸"
        self.toggle_btn.setText(f"{arrow}  {self._title}")


class ArabicEmotionApp(QMainWindow):
    """Main PySide6 window with sidebar navigation, light/dark themes, and status bar."""

    NAV_ITEMS = [
        ("analyze", "Analyser"),
        ("file", "Fichier"),
        ("results", "Résultats"),
        ("history", "Historique"),
        ("about", "À propos"),
    ]

    def __init__(self):
        super().__init__()
        self.bundle = None
        self._inference_thread = None
        self._voice_thread = None
        self._is_recording = False
        self._dark_mode = False
        self._history = []
        self._card_shadows = []

        self.setWindowTitle("Détection d'émotions et de sentiment")
        self.setMinimumSize(940, 720)
        self._setup_ui()
        self._apply_theme()
        self._start_loading_models()

    def _make_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        shadow = QGraphicsDropShadowEffect(card)
        shadow.setBlurRadius(18)
        shadow.setOffset(0, 3)
        shadow.setColor(QColor(15, 23, 42, 20))
        card.setGraphicsEffect(shadow)
        self._card_shadows.append(shadow)
        return card

    def _setup_ui(self):
        self.root_stack = QStackedWidget()
        self.setCentralWidget(self.root_stack)

        # Page 0: Startup loading screen
        self.loading_screen = self._build_loading_screen()
        self.root_stack.addWidget(self.loading_screen)

        # Page 1: Main application layout (header + sidebar + page stack)
        main_page = QWidget()
        outer_layout = QVBoxLayout(main_page)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        outer_layout.addWidget(self._build_header())

        body = QWidget()
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(16, 16, 16, 12)
        body_layout.setSpacing(16)

        self.sidebar = QListWidget()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setFixedWidth(185)
        self.sidebar.setIconSize(QSize(20, 20))
        self.sidebar.setSpacing(4)
        for _key, label in self.NAV_ITEMS:
            item = QListWidgetItem(label)
            item.setSizeHint(QSize(170, 42))
            self.sidebar.addItem(item)
        self.sidebar.setCurrentRow(0)
        self.sidebar.currentRowChanged.connect(self._on_nav_changed)
        body_layout.addWidget(self.sidebar)

        self.pages_stack = QStackedWidget()
        self.pages_stack.addWidget(self._build_analyze_page())
        self.pages_stack.addWidget(self._build_file_placeholder_page())
        self.pages_stack.addWidget(self._build_results_page())
        self.pages_stack.addWidget(self._build_history_page())
        self.pages_stack.addWidget(self._build_about_page())
        body_layout.addWidget(self.pages_stack, 1)

        outer_layout.addWidget(body, 1)
        self.root_stack.addWidget(main_page)
        self.root_stack.setCurrentWidget(self.loading_screen)

        self.status_bar = self.statusBar()
        self.status_bar.showMessage("Chargement des modèles...")

    def _build_loading_screen(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignCenter)

        card = self._make_card()
        card.setFixedWidth(450)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(30, 30, 30, 30)
        card_layout.setSpacing(14)

        title = QLabel("Détection d'émotions et de sentiment")
        title.setAlignment(Qt.AlignCenter)
        title.setObjectName("cardTitle")
        card_layout.addWidget(title)

        self.loading_label = QLabel("Chargement des modèles...")
        self.loading_label.setAlignment(Qt.AlignCenter)
        self.loading_label.setWordWrap(True)
        self.loading_label.setStyleSheet("font-size: 14px; font-weight: 600; color: #2563eb;")
        card_layout.addWidget(self.loading_label)

        self.loading_bar = QProgressBar()
        self.loading_bar.setRange(0, 0)
        self.loading_bar.setTextVisible(False)
        self.loading_bar.setFixedHeight(8)
        card_layout.addWidget(self.loading_bar)

        hint = QLabel("Tweets en arabe · AraBERT · SemEval-2018")
        hint.setAlignment(Qt.AlignCenter)
        hint.setObjectName("mutedText")
        card_layout.addWidget(hint)

        layout.addWidget(card)
        return page

    def _build_header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("headerBanner")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(24, 14, 24, 14)

        text_col = QVBoxLayout()
        text_col.setSpacing(2)

        title = QLabel("Détection d'émotions et de sentiment")
        title.setObjectName("headerTitle")
        subtitle = QLabel("Tweets en arabe · AraBERT · SemEval-2018")
        subtitle.setObjectName("headerSubtitle")
        text_col.addWidget(title)
        text_col.addWidget(subtitle)

        self.theme_btn = QPushButton("Mode sombre")
        self.theme_btn.setObjectName("secondaryBtn")
        self.theme_btn.setCursor(Qt.PointingHandCursor)
        self.theme_btn.clicked.connect(self._toggle_theme)

        header_layout.addLayout(text_col)
        header_layout.addStretch()
        header_layout.addWidget(self.theme_btn)
        return header

    def _build_analyze_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(2, 2, 8, 8)
        layout.setSpacing(14)

        self.alert_label = QLabel()
        self.alert_label.setAlignment(Qt.AlignCenter)
        self.alert_label.setWordWrap(True)
        self.alert_label.setVisible(False)
        layout.addWidget(self.alert_label)

        # Input card
        input_card = self._make_card()
        input_layout = QVBoxLayout(input_card)
        input_layout.setContentsMargins(18, 16, 18, 16)
        input_layout.setSpacing(10)

        input_header = QHBoxLayout()
        input_label = QLabel("Tweet en arabe :")
        input_label.setObjectName("sectionTitle")
        shortcut_hint = QLabel("Ctrl+Entrée pour analyser")
        shortcut_hint.setObjectName("mutedText")
        input_header.addWidget(input_label)
        input_header.addStretch()
        input_header.addWidget(shortcut_hint)
        input_layout.addLayout(input_header)

        self.tweet_input = QTextEdit()
        self.tweet_input.setObjectName("tweetInput")
        self.tweet_input.setLayoutDirection(Qt.RightToLeft)
        text_option = self.tweet_input.document().defaultTextOption()
        text_option.setTextDirection(Qt.RightToLeft)
        text_option.setAlignment(Qt.AlignRight)
        self.tweet_input.document().setDefaultTextOption(text_option)
        self.tweet_input.setFont(QFont("Segoe UI", 13))
        self.tweet_input.setFixedHeight(98)
        self.tweet_input.setPlaceholderText("اكتب التغريدة هنا... (ex : اليوم سعيد جداً الحمد لله 😊)")
        input_layout.addWidget(self.tweet_input)

        # 5 example buttons
        examples_row = QHBoxLayout()
        examples_row.setSpacing(8)
        ex_title = QLabel("Exemples :")
        ex_title.setObjectName("mutedText")
        examples_row.addWidget(ex_title)

        self.example_buttons = []
        for label, sample_text in EXAMPLE_TWEETS:
            btn = QPushButton(label)
            btn.setObjectName("exampleBtn")
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, txt=sample_text: self._fill_example(txt))
            examples_row.addWidget(btn)
            self.example_buttons.append(btn)
        examples_row.addStretch()
        input_layout.addLayout(examples_row)

        # Action row: language selector + mic + Analyser + Effacer
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        btn_row.addStretch()

        self.lang_combo = QComboBox()
        self.lang_combo.setObjectName("langCombo")
        self.lang_combo.addItem("Arabe standard", "ar-SA")
        self.lang_combo.addItem("Darija marocaine", "ar-MA")
        self.lang_combo.setToolTip("Langue pour la saisie vocale")
        btn_row.addWidget(self.lang_combo)

        self.mic_btn = QPushButton()
        self.mic_btn.setCursor(Qt.PointingHandCursor)
        self.mic_btn.setToolTip("Saisie vocale")
        self.mic_btn.clicked.connect(self._on_mic_clicked)
        btn_row.addWidget(self.mic_btn)

        self.analyze_btn = QPushButton("Analyser")
        self.analyze_btn.setObjectName("analyzeBtn")
        self.analyze_btn.setCursor(Qt.PointingHandCursor)
        self.analyze_btn.clicked.connect(self._on_analyze)
        btn_row.addWidget(self.analyze_btn)

        self.clear_btn = QPushButton("Effacer")
        self.clear_btn.setObjectName("secondaryBtn")
        self.clear_btn.setCursor(Qt.PointingHandCursor)
        self.clear_btn.clicked.connect(self._on_clear)
        btn_row.addWidget(self.clear_btn)

        btn_row.addStretch()
        input_layout.addLayout(btn_row)
        layout.addWidget(input_card)

        for seq in ("Ctrl+Return", "Ctrl+Enter"):
            shortcut = QShortcut(QKeySequence(seq), self.tweet_input)
            shortcut.activated.connect(self._on_analyze)

        # Sentiment card
        sentiment_card = self._make_card()
        sent_outer = QVBoxLayout(sentiment_card)
        sent_outer.setContentsMargins(18, 14, 18, 14)
        sent_outer.setSpacing(4)

        sent_layout = QHBoxLayout()
        sent_title = QLabel("Sentiment :")
        sent_title.setObjectName("sectionTitle")

        self.sentiment_value = QLabel("—")
        self.sentiment_value.setStyleSheet(
            "font-size: 15px; font-weight: 700; color: #64748b; padding: 4px 12px;"
        )
        sent_layout.addWidget(sent_title)
        sent_layout.addWidget(self.sentiment_value)
        sent_layout.addStretch()
        sent_outer.addLayout(sent_layout)

        binary_note = QLabel("Le modèle de sentiment est binaire (pas de classe neutre)")
        binary_note.setObjectName("mutedItalic")
        sent_outer.addWidget(binary_note)
        layout.addWidget(sentiment_card)

        # Emotions card
        emotions_card = self._make_card()
        emo_layout = QVBoxLayout(emotions_card)
        emo_layout.setContentsMargins(18, 16, 18, 16)
        emo_layout.setSpacing(8)

        emo_header = QLabel("Émotions détectées :")
        emo_header.setObjectName("sectionTitle")
        emo_layout.addWidget(emo_header)

        self.detected_label = QLabel("Aucune analyse effectuée.")
        self.detected_label.setWordWrap(True)
        self.detected_label.setTextFormat(Qt.RichText)
        self.detected_label.setObjectName("mutedText")
        emo_layout.addWidget(self.detected_label)

        top_title = QLabel("6 émotions les plus probables :")
        top_title.setObjectName("subSectionTitle")
        emo_layout.addWidget(top_title)

        self.emotion_rows = []
        for _ in range(TOP_K_EMOTIONS):
            row = EmotionRowWidget()
            row.setVisible(False)
            self.emotion_rows.append(row)
            emo_layout.addWidget(row)

        legend = QLabel("│ Trait vertical : seuil de décision (seuils.npy)   ● Au-dessus du seuil")
        legend.setObjectName("mutedText")
        emo_layout.addWidget(legend)
        layout.addWidget(emotions_card)

        # Collapsible preprocessed text section
        self.preproc_section = CollapsibleSection("Texte après prétraitement")
        shadow = QGraphicsDropShadowEffect(self.preproc_section)
        shadow.setBlurRadius(18)
        shadow.setOffset(0, 3)
        shadow.setColor(QColor(15, 23, 42, 20))
        self.preproc_section.setGraphicsEffect(shadow)
        self._card_shadows.append(shadow)

        self.cleaned_text_label = QLabel("—")
        self.cleaned_text_label.setObjectName("preprocBox")
        self.cleaned_text_label.setWordWrap(True)
        self.cleaned_text_label.setLayoutDirection(Qt.RightToLeft)
        self.cleaned_text_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.cleaned_text_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.preproc_section.content_layout.addWidget(self.cleaned_text_label)
        layout.addWidget(self.preproc_section)

        layout.addStretch()
        scroll.setWidget(container)
        return scroll

    def _build_file_placeholder_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 2, 2, 2)

        card = self._make_card()
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(24, 24, 24, 24)
        card_layout.setSpacing(10)

        title = QLabel("Analyse par lot (Fichier CSV / Excel)")
        title.setObjectName("cardTitle")
        desc = QLabel("Cette section sera ajoutée à l'étape dédiée au traitement de fichiers.")
        desc.setObjectName("mutedText")
        card_layout.addWidget(title)
        card_layout.addWidget(desc)
        layout.addWidget(card)
        layout.addStretch()
        return page

    def _build_results_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(14)

        card = self._make_card()
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(20, 18, 20, 18)
        card_layout.setSpacing(12)

        heading = QLabel("Performances d'évaluation des modèles")
        heading.setObjectName("cardTitle")
        card_layout.addWidget(heading)

        subtitle = QLabel(
            f"Architecture de base : {BASE_MODEL_NAME} (MAX_LENGTH = {MAX_LENGTH})"
        )
        subtitle.setObjectName("mutedText")
        card_layout.addWidget(subtitle)

        table = QTableWidget(len(MODEL_METRICS_ROWS), 3)
        table.setHorizontalHeaderLabels(
            ["Métrique", "Émotions (multi-label)", "Sentiment (binaire)"]
        )
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.NoSelection)
        table.verticalHeader().setVisible(False)
        table.setFixedHeight(175)

        for row_idx, (metric, emo_val, sent_val) in enumerate(MODEL_METRICS_ROWS):
            metric_item = QTableWidgetItem(metric)
            metric_item.setFont(QFont("Segoe UI", 10, QFont.Bold))
            emo_item = QTableWidgetItem(emo_val)
            emo_item.setTextAlignment(Qt.AlignCenter)
            sent_item = QTableWidgetItem(sent_val)
            sent_item.setTextAlignment(Qt.AlignCenter)

            table.setItem(row_idx, 0, metric_item)
            table.setItem(row_idx, 1, emo_item)
            table.setItem(row_idx, 2, sent_item)

        header = table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        card_layout.addWidget(table)

        note = QLabel(
            "Les probabilités des 11 émotions (sigmoid) sont comparées aux seuils "
            "de décision enregistrés dans seuils.npy. Le sentiment est prédit par argmax "
            "(0 = Négatif, 1 = Positif)."
        )
        note.setWordWrap(True)
        note.setObjectName("mutedText")
        card_layout.addWidget(note)

        layout.addWidget(card)
        layout.addStretch()
        return page

    def _build_history_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 2, 2, 2)

        card = self._make_card()
        hist_layout = QVBoxLayout(card)
        hist_layout.setContentsMargins(18, 16, 18, 16)
        hist_layout.setSpacing(12)

        hist_header = QHBoxLayout()
        hist_title = QLabel("Historique des tweets analysés")
        hist_title.setObjectName("cardTitle")

        self.export_btn = QPushButton("Exporter en CSV")
        self.export_btn.setObjectName("secondaryBtn")
        self.export_btn.setEnabled(False)
        self.export_btn.setCursor(Qt.PointingHandCursor)
        self.export_btn.clicked.connect(self._on_export_csv)

        hist_header.addWidget(hist_title)
        hist_header.addStretch()
        hist_header.addWidget(self.export_btn)
        hist_layout.addLayout(hist_header)

        self.history_table = QTableWidget(0, 4)
        self.history_table.setHorizontalHeaderLabels(
            ["Heure", "Tweet", "Sentiment", "Émotions détectées"]
        )
        self.history_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.history_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.history_table.verticalHeader().setVisible(False)
        header = self.history_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        hist_layout.addWidget(self.history_table, 1)

        layout.addWidget(card, 1)
        return page

    def _build_about_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 2, 2, 2)

        card = self._make_card()
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(22, 20, 22, 20)
        card_layout.setSpacing(12)

        title = QLabel("À propos du projet")
        title.setObjectName("cardTitle")
        card_layout.addWidget(title)

        details = QLabel(
            "<b>Projet :</b> Détection d'émotions et de sentiment sur des tweets arabes<br><br>"
            "<b>Formation :</b> Master Sciences et Ingénierie de Données<br><br>"
            "<b>Jeu de données :</b> SemEval-2018 (Affect in Tweets — Arabe)<br><br>"
            "<b>Modèles :</b> AraBERT (<code>aubmindlab/bert-base-arabertv02-twitter</code>, "
            f"<code>MAX_LENGTH = {MAX_LENGTH}</code>)<br>"
            "• <b>Émotions :</b> classification multi-étiquettes (11 émotions, sigmoid + seuils optimisés)<br>"
            "• <b>Sentiment :</b> classification binaire (Positif / Négatif, argmax)<br><br>"
            "<b>Prétraitement :</b> AraBERTPreprocessor (avec conservation des emojis), "
            "conversion des emojis via Arabic Emojipedia, normalisation de l'arabe."
        )
        details.setWordWrap(True)
        details.setTextFormat(Qt.RichText)
        details.setStyleSheet("font-size: 13px; line-height: 1.6;")
        card_layout.addWidget(details)

        layout.addWidget(card)
        layout.addStretch()
        return page

    def _toggle_theme(self):
        self._dark_mode = not self._dark_mode
        self._apply_theme()

    def _apply_theme(self):
        dark = self._dark_mode
        self.theme_btn.setText("Thème clair" if dark else "Thème sombre")

        bg = "#0f172a" if dark else "#f8fafc"
        card_bg = "#1e293b" if dark else "#ffffff"
        border = "#334155" if dark else "#e2e8f0"
        input_bg = "#0f172a" if dark else "#ffffff"
        input_border = "#475569" if dark else "#cbd5e1"
        text_primary = "#f8fafc" if dark else "#0f172a"
        text_secondary = "#cbd5e1" if dark else "#334155"
        text_muted = "#94a3b8" if dark else "#64748b"
        accent = "#3b82f6" if dark else "#2563eb"
        accent_hover = "#2563eb" if dark else "#1d4ed8"
        hover_bg = "#334155" if dark else "#f1f5f9"
        pill_bg = "#334155" if dark else "#f1f5f9"
        pill_hover_bg = "#1e3a8a" if dark else "#dbeafe"
        header_grad = (
            "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #172554, stop:1 #1e293b)"
            if dark
            else "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #eff6ff, stop:1 #f8fafc)"
        )
        sidebar_selected = "#1e3a8a" if dark else "#dbeafe"
        sidebar_selected_text = "#ffffff" if dark else "#1d4ed8"

        self.setStyleSheet(
            f"""
            QMainWindow, QWidget {{
                background-color: {bg};
                color: {text_primary};
                font-family: "Segoe UI";
            }}
            QFrame#headerBanner {{
                background: {header_grad};
                border-bottom: 1px solid {border};
            }}
            QLabel#headerTitle {{
                background: transparent;
                font-size: 20px;
                font-weight: 700;
                color: {text_primary};
            }}
            QLabel#headerSubtitle {{
                background: transparent;
                font-size: 12px;
                color: {text_muted};
            }}
            QListWidget#sidebar {{
                background-color: {card_bg};
                border: 1px solid {border};
                border-radius: 12px;
                padding: 8px;
                outline: none;
            }}
            QListWidget#sidebar::item {{
                border-radius: 8px;
                padding: 6px 10px;
                color: {text_secondary};
                font-size: 13px;
                font-weight: 600;
            }}
            QListWidget#sidebar::item:hover {{
                background-color: {hover_bg};
            }}
            QListWidget#sidebar::item:selected {{
                background-color: {sidebar_selected};
                color: {sidebar_selected_text};
            }}
            QFrame#card {{
                background-color: {card_bg};
                border: 1px solid {border};
                border-radius: 12px;
            }}
            QFrame#card QLabel, QFrame#card QWidget {{
                background-color: transparent;
            }}
            QLabel#cardTitle {{
                font-size: 17px;
                font-weight: 700;
                color: {text_primary};
            }}
            QLabel#sectionTitle {{
                font-size: 14px;
                font-weight: 700;
                color: {text_primary};
            }}
            QLabel#subSectionTitle {{
                font-size: 13px;
                font-weight: 600;
                color: {text_secondary};
                margin-top: 4px;
            }}
            QLabel#mutedText {{
                font-size: 12px;
                color: {text_muted};
            }}
            QLabel#mutedItalic {{
                font-size: 11px;
                color: {text_muted};
                font-style: italic;
            }}
            QLabel#preprocBox {{
                font-size: 13px;
                color: {text_primary};
                background-color: {bg};
                border: 1px solid {border};
                border-radius: 8px;
                padding: 10px;
            }}
            QTextEdit#tweetInput {{
                background-color: {input_bg};
                border: 1px solid {input_border};
                border-radius: 8px;
                padding: 10px;
                color: {text_primary};
            }}
            QTextEdit#tweetInput:focus {{
                border: 2px solid {accent};
            }}
            QPushButton#analyzeBtn {{
                background-color: {accent};
                color: #ffffff;
                border: none;
                border-radius: 8px;
                padding: 9px 22px;
                font-size: 14px;
                font-weight: 600;
            }}
            QPushButton#analyzeBtn:hover {{
                background-color: {accent_hover};
            }}
            QPushButton#analyzeBtn:disabled {{
                background-color: #64748b;
                color: #cbd5e1;
            }}
            QPushButton#secondaryBtn {{
                background-color: {card_bg};
                color: {text_secondary};
                border: 1px solid {input_border};
                border-radius: 8px;
                padding: 8px 14px;
                font-size: 13px;
                font-weight: 600;
            }}
            QPushButton#secondaryBtn:hover {{
                background-color: {hover_bg};
                border-color: {accent};
            }}
            QPushButton#secondaryBtn:disabled {{
                color: {text_muted};
                border-color: {border};
            }}
            QPushButton#exampleBtn {{
                background-color: {pill_bg};
                color: {text_secondary};
                border: 1px solid {border};
                border-radius: 14px;
                padding: 5px 12px;
                font-size: 12px;
                font-weight: 600;
            }}
            QPushButton#exampleBtn:hover {{
                background-color: {pill_hover_bg};
                border-color: {accent};
                color: {sidebar_selected_text};
            }}
            QPushButton#collapsibleToggle {{
                text-align: left;
                background: transparent;
                border: none;
                font-size: 13px;
                font-weight: 600;
                color: {text_secondary};
                padding: 2px 0;
            }}
            QPushButton#collapsibleToggle:hover {{
                color: {accent};
            }}
            QComboBox#langCombo {{
                background-color: {card_bg};
                border: 1px solid {input_border};
                border-radius: 8px;
                padding: 7px 12px;
                font-size: 13px;
                color: {text_primary};
                min-height: 22px;
            }}
            QComboBox#langCombo:hover {{
                border-color: {accent};
            }}
            QComboBox#langCombo QAbstractItemView {{
                background-color: {card_bg};
                color: {text_primary};
                selection-background-color: {sidebar_selected};
            }}
            QTableWidget {{
                background-color: {card_bg};
                border: 1px solid {border};
                border-radius: 8px;
                gridline-color: {border};
                font-size: 12px;
                color: {text_primary};
            }}
            QHeaderView::section {{
                background-color: {bg};
                color: {text_secondary};
                font-weight: 700;
                border: none;
                border-bottom: 1px solid {border};
                padding: 8px;
            }}
            QProgressBar {{
                background-color: {border};
                border-radius: 4px;
                border: none;
            }}
            QProgressBar::chunk {{
                background-color: {accent};
                border-radius: 4px;
            }}
            QStatusBar {{
                background-color: {card_bg};
                color: {text_secondary};
                border-top: 1px solid {border};
                font-size: 12px;
                padding: 2px 8px;
            }}
            """
        )

        # Update dynamic icons, shadows, and bar colors
        shadow_color = QColor(0, 0, 0, 90) if dark else QColor(15, 23, 42, 20)
        for shadow in self._card_shadows:
            shadow.setColor(shadow_color)

        icon_color = "#e2e8f0" if dark else "#1e293b"
        self._mic_icon = _create_mic_icon(icon_color)
        if not self._is_recording:
            self._set_mic_idle_style()

        for idx, (nav_key, _label) in enumerate(self.NAV_ITEMS):
            item = self.sidebar.item(idx)
            is_selected = idx == self.sidebar.currentRow()
            nav_color = (
                ("#ffffff" if dark else "#1d4ed8")
                if is_selected
                else ("#cbd5e1" if dark else "#475569")
            )
            item.setIcon(_create_nav_icon(nav_key, nav_color))

        for row in self.emotion_rows:
            row.set_theme(dark)

    def _on_nav_changed(self, row: int):
        if 0 <= row < self.pages_stack.count():
            self.pages_stack.setCurrentIndex(row)
            for idx, (nav_key, _label) in enumerate(self.NAV_ITEMS):
                is_selected = idx == row
                nav_color = (
                    ("#ffffff" if self._dark_mode else "#1d4ed8")
                    if is_selected
                    else ("#cbd5e1" if self._dark_mode else "#475569")
                )
                self.sidebar.item(idx).setIcon(_create_nav_icon(nav_key, nav_color))

    def _set_alert(self, message: str = "", kind: str = ""):
        if not message:
            self.alert_label.setVisible(False)
            return

        styles = {
            "active": (
                "font-size: 12px; font-weight: 600; color: #1d4ed8; "
                "background-color: #dbeafe; border: 1px solid #93c5fd; "
                "border-radius: 8px; padding: 6px 12px;"
            ),
            "warning": (
                "font-size: 12px; font-weight: 600; color: #b45309; "
                "background-color: #fef3c7; border: 1px solid #fcd34d; "
                "border-radius: 8px; padding: 6px 12px;"
            ),
            "error": (
                "font-size: 12px; font-weight: 600; color: #b91c1c; "
                "background-color: #fee2e2; border: 1px solid #fca5a5; "
                "border-radius: 8px; padding: 6px 12px;"
            ),
            "success": (
                "font-size: 12px; font-weight: 600; color: #15803d; "
                "background-color: #dcfce7; border: 1px solid #86efac; "
                "border-radius: 8px; padding: 6px 12px;"
            ),
        }
        self.alert_label.setText(message)
        self.alert_label.setStyleSheet(styles.get(kind, styles["active"]))
        self.alert_label.setVisible(True)

    def _set_mic_idle_style(self):
        bg = "#1e293b" if self._dark_mode else "#ffffff"
        border = "#475569" if self._dark_mode else "#cbd5e1"
        hover_bg = "#334155" if self._dark_mode else "#f1f5f9"
        accent = "#3b82f6" if self._dark_mode else "#2563eb"
        self.mic_btn.setIcon(self._mic_icon)
        self.mic_btn.setIconSize(QSize(20, 20))
        self.mic_btn.setText("")
        self.mic_btn.setMinimumSize(44, 38)
        self.mic_btn.setStyleSheet(
            f"""
            QPushButton {{
                background-color: {bg};
                border: 1px solid {border};
                border-radius: 8px;
                padding: 6px 10px;
            }}
            QPushButton:hover {{
                background-color: {hover_bg};
                border: 1px solid {accent};
            }}
            QPushButton:disabled {{
                opacity: 0.5;
            }}
            """
        )

    def _set_mic_recording_style(self):
        self.mic_btn.setIcon(QIcon())
        self.mic_btn.setText("Arrêter")
        self.mic_btn.setMinimumSize(92, 38)
        self.mic_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #dc2626;
                color: #ffffff;
                border: none;
                border-radius: 8px;
                padding: 8px 16px;
                font-size: 14px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #b91c1c;
            }
            QPushButton:disabled {
                background-color: #fca5a5;
            }
            """
        )

    def _set_controls_busy(self, busy: bool):
        enabled = not busy and self.bundle is not None
        self.analyze_btn.setEnabled(enabled)
        self.clear_btn.setEnabled(not busy)
        self.mic_btn.setEnabled(enabled)
        self.lang_combo.setEnabled(not busy)
        for btn in self.example_buttons:
            btn.setEnabled(not busy)

    def _fill_example(self, text: str):
        self.tweet_input.setPlainText(text)
        self.tweet_input.setFocus()
        self._set_alert()

    def _on_clear(self):
        self.tweet_input.clear()
        self.sentiment_value.setText("—")
        self.sentiment_value.setStyleSheet(
            "font-size: 15px; font-weight: 700; color: #64748b; padding: 4px 12px;"
        )
        self.detected_label.setText("Aucune analyse effectuée.")
        for row in self.emotion_rows:
            row.setVisible(False)
        self.cleaned_text_label.setText("—")
        self._set_alert()
        if self.bundle is not None:
            self.status_bar.showMessage("Modèles chargés")

    def _start_loading_models(self):
        self._loader_thread = ModelLoaderThread()
        self._loader_thread.loaded.connect(self._on_models_loaded)
        self._loader_thread.failed.connect(self._on_models_failed)
        self._loader_thread.start()

    def _on_models_loaded(self, bundle: ModelBundle):
        self.bundle = bundle
        self.root_stack.setCurrentIndex(1)
        self._set_controls_busy(False)
        self.status_bar.showMessage("Modèles chargés")

    def _on_models_failed(self, error_msg: str):
        self.loading_bar.setRange(0, 1)
        self.loading_bar.setValue(0)
        self.loading_label.setText(f"Erreur lors du chargement des modèles :\n{error_msg}")
        self.loading_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #dc2626;")
        self.status_bar.showMessage("Erreur lors du chargement des modèles")

    def _on_mic_clicked(self):
        if self.bundle is None:
            return

        if not self._is_recording:
            self._is_recording = True
            self._set_mic_recording_style()
            self.analyze_btn.setEnabled(False)
            self.clear_btn.setEnabled(False)
            self.lang_combo.setEnabled(False)
            for btn in self.example_buttons:
                btn.setEnabled(False)
            self._set_alert(
                "Enregistrement en cours... Cliquez sur « Arrêter » pour transcrire.",
                "active",
            )
            self.status_bar.showMessage("Enregistrement vocal en cours...")

            language = self.lang_combo.currentData()
            self._voice_thread = VoiceInputThread(language=language)
            self._voice_thread.transcribing.connect(self._on_voice_transcribing)
            self._voice_thread.recognized.connect(self._on_voice_recognized)
            self._voice_thread.failed.connect(self._on_voice_failed)
            self._voice_thread.start()
        else:
            if self._voice_thread is not None:
                self.mic_btn.setEnabled(False)
                self._voice_thread.stop_recording()

    def _reset_mic_state(self):
        self._is_recording = False
        self._set_mic_idle_style()
        self._set_controls_busy(False)

    def _on_voice_transcribing(self):
        self._set_alert("Transcription en cours...", "active")
        self.status_bar.showMessage("Transcription vocale en cours...")

    def _on_voice_recognized(self, text: str):
        self._reset_mic_state()
        self._set_alert()
        self.tweet_input.setPlainText(text)
        self._on_analyze()

    def _on_voice_failed(self, error_msg: str):
        self._reset_mic_state()
        self._set_alert(error_msg, "error")
        self.status_bar.showMessage("Erreur de saisie vocale")

    def _on_analyze(self):
        if self.bundle is None:
            return

        tweet = self.tweet_input.toPlainText().strip()
        if not tweet:
            self._set_alert(
                "Veuillez saisir un tweet en arabe avant d'analyser.",
                "warning",
            )
            return

        self._set_alert()
        self._set_controls_busy(True)
        self.status_bar.showMessage("Analyse en cours...")

        self._inference_thread = InferenceThread(self.bundle, tweet)
        self._inference_thread.finished_prediction.connect(self._on_prediction_ready)
        self._inference_thread.failed.connect(self._on_prediction_failed)
        self._inference_thread.start()

    def _on_prediction_ready(self, result: dict):
        self._set_controls_busy(False)
        self.status_bar.showMessage("Analyse terminée")

        # Sentiment: 0 = Négatif (rouge), 1 = Positif (vert), sans pourcentage
        sentiment_text = "Positif" if result["sentiment_label"] == 1 else "Négatif"
        if result["sentiment_label"] == 1:
            self.sentiment_value.setText("Positif")
            self.sentiment_value.setStyleSheet(
                "font-size: 15px; font-weight: 700; color: #15803d; "
                "background-color: #dcfce7; border-radius: 6px; padding: 4px 12px;"
            )
        else:
            self.sentiment_value.setText("Négatif")
            self.sentiment_value.setStyleSheet(
                "font-size: 15px; font-weight: 700; color: #b91c1c; "
                "background-color: #fee2e2; border-radius: 6px; padding: 4px 12px;"
            )

        # Detected emotions with French labels and per-emotion colors
        detected_keys = result["detected_emotions"]
        detected_fr = [EMOTION_LABELS_FR.get(key, key) for key in detected_keys]
        if detected_keys:
            badges = " ".join(
                f"<span style='background-color:{EMOTION_COLORS.get(key, '#2563eb')}; "
                f"color:#ffffff; padding:2px 8px; border-radius:10px; font-weight:600;'>"
                f"{EMOTION_LABELS_FR.get(key, key)}</span>"
                for key in detected_keys
            )
            self.detected_label.setText(f"<div style='line-height: 1.8;'>{badges}</div>")
        else:
            self.detected_label.setText("Aucune émotion détectée au-dessus du seuil.")

        # Top 6 emotions with per-emotion color and vertical threshold line
        for row, item in zip(self.emotion_rows, result["top_emotions"]):
            key = item["key"]
            row.update_row(
                label_fr=EMOTION_LABELS_FR.get(key, key),
                color_hex=EMOTION_COLORS.get(key, "#2563eb"),
                prob=item["prob"],
                threshold=item["threshold"],
                detected=item["detected"],
            )
            row.setVisible(True)

        # Collapsible preprocessed text
        self.cleaned_text_label.setText(result["cleaned_text"] or "—")

        # Append to history
        self._append_history(
            tweet=result["raw_tweet"],
            cleaned_text=result["cleaned_text"],
            sentiment=sentiment_text,
            detected_fr=detected_fr,
        )

    def _append_history(
        self,
        tweet: str,
        cleaned_text: str,
        sentiment: str,
        detected_fr: list,
    ):
        timestamp = datetime.now().strftime("%H:%M:%S")
        emotions_str = ", ".join(detected_fr) if detected_fr else "Aucune"
        entry = {
            "heure": timestamp,
            "tweet": tweet,
            "tweet_nettoye": cleaned_text,
            "sentiment": sentiment,
            "emotions": emotions_str,
        }
        self._history.insert(0, entry)

        self.history_table.insertRow(0)
        time_item = QTableWidgetItem(timestamp)
        time_item.setTextAlignment(Qt.AlignCenter)

        tweet_item = QTableWidgetItem(tweet)
        tweet_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

        sent_item = QTableWidgetItem(sentiment)
        sent_item.setTextAlignment(Qt.AlignCenter)
        sent_item.setForeground(
            QColor("#15803d") if sentiment == "Positif" else QColor("#b91c1c")
        )
        sent_item.setFont(QFont("Segoe UI", 9, QFont.Bold))

        emo_item = QTableWidgetItem(emotions_str)

        self.history_table.setItem(0, 0, time_item)
        self.history_table.setItem(0, 1, tweet_item)
        self.history_table.setItem(0, 2, sent_item)
        self.history_table.setItem(0, 3, emo_item)
        self.export_btn.setEnabled(True)

    def _on_export_csv(self):
        if not self._history:
            return

        default_path = str(BASE_DIR / "historique_tweets.csv")
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Exporter l'historique en CSV",
            default_path,
            "Fichiers CSV (*.csv)",
        )
        if not file_path:
            return

        try:
            with open(file_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["heure", "tweet", "tweet_nettoye", "sentiment", "emotions"],
                )
                writer.writeheader()
                writer.writerows(self._history)
            self.status_bar.showMessage(f"Historique exporté vers {Path(file_path).name}")
        except OSError as exc:
            self._set_alert(f"Erreur lors de l'export CSV : {exc}", "error")

    def _on_prediction_failed(self, error_msg: str):
        self._set_controls_busy(False)
        self._set_alert(f"Erreur d'inférence : {error_msg}", "error")
        self.status_bar.showMessage("Erreur d'analyse")

    def closeEvent(self, event):
        if self._voice_thread is not None and self._voice_thread.isRunning():
            self._voice_thread.stop_recording()
            self._voice_thread.wait(500)
        super().closeEvent(event)


def main():
    app = QApplication([])
    app.setFont(QFont("Segoe UI", 10))
    window = ArabicEmotionApp()
    window.show()
    app.exec()


if __name__ == "__main__":
    main()
