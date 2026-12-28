import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

WEB_APP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = WEB_APP_DIR / "data"
DB_PATH = DATA_DIR / "history.db"


def _get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_history_db(db_path: Path = DB_PATH) -> None:
    """Initialise la base SQLite persistante pour l'historique des analyses."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                raw_text TEXT NOT NULL,
                cleaned_text TEXT NOT NULL,
                model_used TEXT NOT NULL,
                detected_emotions_json TEXT NOT NULL,
                emotion_scores_json TEXT NOT NULL,
                polarity TEXT,
                polarity_confidence REAL,
                threshold_factor REAL NOT NULL DEFAULT 1.0,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_analysis(result: Dict[str, Any], db_path: Path = DB_PATH) -> int:
    """Enregistre une prédiction complète dans SQLite et retourne son ID."""
    init_history_db(db_path)
    detected_fr = [item["label_fr"] for item in result.get("detected_emotions", [])]
    scores_map = {
        item["label_fr"]: round(item["prob_pct"], 2)
        for item in result.get("emotions", [])
    }
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with _get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO analyses (
                raw_text,
                cleaned_text,
                model_used,
                detected_emotions_json,
                emotion_scores_json,
                polarity,
                polarity_confidence,
                threshold_factor,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result["raw_tweet"],
                result["cleaned_text"],
                result["model_choice"],
                json.dumps(detected_fr, ensure_ascii=False),
                json.dumps(scores_map, ensure_ascii=False),
                result.get("sentiment_text"),
                result.get("sentiment_confidence_pct"),
                float(result.get("threshold_factor", 1.0)),
                created_at,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def fetch_analyses(
    search_query: str = "",
    model_filter: str = "Tous",
    polarity_filter: str = "Toutes",
    db_path: Path = DB_PATH,
) -> List[Dict[str, Any]]:
    """Récupère les analyses avec filtres optionnels (texte, modèle, polarité)."""
    init_history_db(db_path)
    clauses = []
    params: List[Any] = []

    if search_query.strip():
        like_term = f"%{search_query.strip()}%"
        clauses.append("(raw_text LIKE ? OR cleaned_text LIKE ? OR detected_emotions_json LIKE ?)")
        params.extend([like_term, like_term, like_term])

    if model_filter != "Tous":
        clauses.append("model_used = ?")
        params.append(model_filter)

    if polarity_filter == "Non demandée":
        clauses.append("polarity IS NULL")
    elif polarity_filter != "Toutes":
        clauses.append("polarity = ?")
        params.append(polarity_filter)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"SELECT * FROM analyses {where_sql} ORDER BY id DESC"

    with _get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()

    records: List[Dict[str, Any]] = []
    for row in rows:
        records.append(
            {
                "id": row["id"],
                "raw_text": row["raw_text"],
                "cleaned_text": row["cleaned_text"],
                "model_used": row["model_used"],
                "detected_emotions": json.loads(row["detected_emotions_json"]),
                "emotion_scores": json.loads(row["emotion_scores_json"]),
                "polarity": row["polarity"],
                "polarity_confidence": row["polarity_confidence"],
                "threshold_factor": row["threshold_factor"],
                "created_at": row["created_at"],
            }
        )
    return records


def delete_analysis(analysis_id: int, db_path: Path = DB_PATH) -> None:
    """Supprime une analyse ciblée par son identifiant."""
    init_history_db(db_path)
    with _get_connection(db_path) as conn:
        conn.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
        conn.commit()


def clear_history(db_path: Path = DB_PATH) -> None:
    """Vide entièrement l'historique persistant."""
    init_history_db(db_path)
    with _get_connection(db_path) as conn:
        conn.execute("DELETE FROM analyses")
        conn.commit()
