import hashlib
import io
from typing import Optional, Tuple

import speech_recognition as sr


def transcribe_wav_bytes(
    wav_bytes: bytes,
    language: str = "ar-SA",
) -> Tuple[Optional[str], Optional[str], str]:
    """Transcrit un flux audio WAV enregistré par le navigateur via SpeechRecognition."""
    digest = hashlib.sha256(wav_bytes).hexdigest()
    recognizer = sr.Recognizer()

    try:
        with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
            audio_data = recognizer.record(source)
    except Exception as exc:
        return None, f"Format audio non lisible ({exc}). Veuillez réessayer.", digest

    try:
        text = recognizer.recognize_google(audio_data, language=language).strip()
    except sr.UnknownValueError:
        return (
            None,
            "Aucune parole comprise. Veuillez parler distinctement puis réessayer.",
            digest,
        )
    except sr.RequestError:
        return (
            None,
            "Impossible de contacter le service Google Speech Recognition (vérifiez votre connexion Internet).",
            digest,
        )
    except Exception as exc:
        return None, f"Erreur lors de la transcription vocale : {exc}", digest

    if not text:
        return None, "Aucune parole détectée dans l'enregistrement.", digest

    return text, None, digest
