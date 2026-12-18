"""SQLite veritabanı işlemleri.

Bağlantı kurma, tabloları oluşturma, video ve sonuç kaydetme,
deney geçmişini listeleme ve tek bir sonucu yükleme fonksiyonları burada olur.

Tasarım notları:
- Her fonksiyon kendi kısa ömürlü bağlantısını açar. Streamlit her etkileşimde betiği yeniden
  çalıştırdığı ve farklı iş parçacıkları kullanabildiği için paylaşılan bağlantı tutulmaz.
- Dizi verileri (ısı haritası, ROI, sinyal, yörüngeler) veritabanına değil, run klasöründeki
  .npz dosyalarına yazılır (bkz. pipeline.py). Tabloda yalnızca sayısal sonuçlar ve klasör yolu durur.
- db_path parametresi verilmezse config.DB_PATH, o da yoksa data/daphniavision.db kullanılır.

Sorumlu: Ali
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path
from typing import Any

from daphniavision import config
from daphniavision.schemas import (
    AnalysisResult,
    AnalysisType,
    AnalysisWarning,
    ExperimentMeta,
    HeartMetrics,
    LocomotionMetrics,
    Overrides,
    RunStatus,
    VideoInfo,
)

_SCHEMA_FILE = Path(__file__).with_name("models.sql")

# Şemaya sonradan eklenen sütunlar: eski veritabanlarına init_db() sırasında ALTER TABLE ile eklenir.
_ADDED_COLUMNS: dict[str, list[tuple[str, str]]] = {
    "videos": [
        ("fps", "REAL"), ("duration_s", "REAL"), ("width", "INTEGER"), ("height", "INTEGER"),
        ("codec", "TEXT"), ("is_vfr", "INTEGER"),
    ],
    "heart_results": [
        ("bpm_fft", "REAL"), ("bpm_peaks", "REAL"), ("duration_s", "REAL"), ("peak_freq_hz", "REAL"),
        ("snr", "REAL"), ("roi_source", "TEXT NOT NULL DEFAULT ''"),
        ("missed_beat_count", "INTEGER NOT NULL DEFAULT 0"),
    ],
}

# HeartMetrics'in veritabanına yazılan skaler alanları (heart_results sütunlarıyla aynı adlar).
# beat_times (dizi) ve warnings (liste) yazılmaz: diziler artifacts.npz'de, uyarılar analysis_runs'ta durur.
_HEART_NOT_STORED: frozenset[str] = frozenset({"beat_times", "warnings"})
HEART_DB_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(HeartMetrics) if f.name not in _HEART_NOT_STORED)


def default_db_path() -> Path:
    """Varsayılan veritabanı yolu (config.DB_PATH)."""
    return Path(config.DB_PATH)


# ---------------------------------------------------------------------------
# Bağlantı ve kurulum
# ---------------------------------------------------------------------------


@contextmanager
def connect(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Bağlantı açar; blok sorunsuz biterse commit, hata olursa rollback yapar ve bağlantıyı kapatır."""
    path = Path(db_path) if db_path else default_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> Path:
    """Tabloları oluşturur (yoksa). Tekrar çağrılması güvenlidir. Kullanılan yolu döndürür."""
    path = Path(db_path) if db_path else default_db_path()
    with connect(path) as conn:
        conn.executescript(_SCHEMA_FILE.read_text(encoding="utf-8"))
        _migrate(conn)
    return path


def _migrate(conn: sqlite3.Connection) -> None:
    """Eski veritabanlarında eksik sütunları ekler (veri kaybı olmadan)."""
    for table, columns in _ADDED_COLUMNS.items():
        existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        for name, sql_type in columns:
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")


# ---------------------------------------------------------------------------
# Seri ve video
# ---------------------------------------------------------------------------


def get_or_create_series(name: str, db_path: str | Path | None = None) -> int | None:
    """Seri adına karşılık gelen id'yi döndürür; yoksa oluşturur. Boş ad için None."""
    name = name.strip()
    if not name:
        return None
    with connect(db_path) as conn:
        conn.execute("INSERT OR IGNORE INTO series(name) VALUES (?)", (name,))
        row = conn.execute("SELECT id FROM series WHERE name = ?", (name,)).fetchone()
        return int(row["id"])


def list_series(db_path: str | Path | None = None) -> list[str]:
    with connect(db_path) as conn:
        return [r["name"] for r in conn.execute("SELECT name FROM series ORDER BY name")]


def add_video(
    meta: ExperimentMeta,
    file_path: str | Path,
    original_name: str = "",
    db_path: str | Path | None = None,
) -> int:
    """Yüklenen videoyu ve deney bilgilerini kaydeder, video_id döndürür."""
    series_id = get_or_create_series(meta.series_name, db_path)
    with connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO videos (series_id, analysis_type, file_path, original_name, substance, dose,
                                dose_unit, is_control, temperature_c, age_days, body_length_mm,
                                fixation_method, wait_time_min, notes, meta_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                series_id,
                meta.analysis_type.value,
                str(file_path),
                original_name,
                meta.substance,
                meta.dose,
                meta.dose_unit,
                int(meta.is_control),
                meta.temperature_c,
                meta.age_days,
                meta.body_length_mm,
                meta.fixation_method,
                meta.wait_time_min,
                meta.notes,
                json.dumps(meta.to_dict(), ensure_ascii=False),
            ),
        )
        return int(cur.lastrowid)


def update_video_info(video_id: int, info: VideoInfo, db_path: str | Path | None = None) -> None:
    """Ön işlemede okunan video bilgisini (FPS, süre, çözünürlük, codec, VFR) videoya yazar."""
    with connect(db_path) as conn:
        conn.execute(
            "UPDATE videos SET fps = ?, duration_s = ?, width = ?, height = ?, codec = ?, is_vfr = ? WHERE id = ?",
            (info.fps, info.duration_s, info.width, info.height, info.codec, int(info.is_vfr), video_id),
        )


def get_video(video_id: int, db_path: str | Path | None = None) -> dict[str, Any] | None:
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
        return dict(row) if row else None


# ---------------------------------------------------------------------------
# Analiz çalıştırmaları (run)
# ---------------------------------------------------------------------------


def create_run(
    video_id: int,
    overrides: Overrides | None = None,
    db_path: str | Path | None = None,
) -> str:
    """Yeni bir run kaydı açar (durum: beklemede) ve run_id döndürür."""
    run_id = uuid.uuid4().hex
    overrides_json = json.dumps((overrides or Overrides()).to_dict(), ensure_ascii=False)
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO analysis_runs (run_id, video_id, status, overrides_json) VALUES (?, ?, ?, ?)",
            (run_id, video_id, RunStatus.PENDING.value, overrides_json),
        )
    return run_id


def update_run(
    run_id: str,
    *,
    status: RunStatus | None = None,
    stage: str | None = None,
    progress: float | None = None,
    error: str | None = None,
    artifacts_dir: str | None = None,
    db_path: str | Path | None = None,
) -> None:
    """Run'ın durum/ilerleme alanlarını günceller. Yalnızca verilen alanlar değişir.

    Durum 'tamamlandi' veya 'hata' olduğunda finished_at otomatik doldurulur.
    """
    sets: list[str] = []
    params: list[Any] = []
    if status is not None:
        sets.append("status = ?")
        params.append(status.value)
        if status in (RunStatus.DONE, RunStatus.FAILED):
            sets.append("finished_at = datetime('now')")
    if stage is not None:
        sets.append("stage = ?")
        params.append(stage)
    if progress is not None:
        sets.append("progress = ?")
        params.append(float(min(max(progress, 0.0), 1.0)))
    if error is not None:
        sets.append("error = ?")
        params.append(error)
    if artifacts_dir is not None:
        sets.append("artifacts_dir = ?")
        params.append(artifacts_dir)
    if not sets:
        return
    params.append(run_id)
    with connect(db_path) as conn:
        conn.execute(f"UPDATE analysis_runs SET {', '.join(sets)} WHERE run_id = ?", params)


def get_run(run_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Run kaydını video bilgileriyle birlikte döndürür (durum takibi için)."""
    with connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT r.*, v.analysis_type, v.original_name, v.file_path, v.substance
            FROM analysis_runs r JOIN videos v ON v.id = r.video_id
            WHERE r.run_id = ?
            """,
            (run_id,),
        ).fetchone()
        return dict(row) if row else None


# ---------------------------------------------------------------------------
# Sonuç kaydetme ve yükleme
# ---------------------------------------------------------------------------


def save_result(result: AnalysisResult, db_path: str | Path | None = None) -> None:
    """Analiz sonucunu kaydeder ve run'ı 'tamamlandi' olarak işaretler.

    Aynı run_id için tekrar çağrılırsa eski sonuç satırları değiştirilir.
    """
    with connect(db_path) as conn:
        if result.heart is not None:
            h = result.heart.to_dict()
            cols = ", ".join(("run_id", *HEART_DB_FIELDS))
            marks = ", ".join("?" * (len(HEART_DB_FIELDS) + 1))
            conn.execute(
                f"INSERT OR REPLACE INTO heart_results ({cols}) VALUES ({marks})",
                (result.run_id, *(h[name] for name in HEART_DB_FIELDS)),
            )
        conn.execute("DELETE FROM well_results WHERE run_id = ?", (result.run_id,))
        conn.executemany(
            """
            INSERT INTO well_results
                (run_id, well_label, group_name, dose, is_control, mean_speed_mm_s, max_speed_mm_s,
                 distance_mm, freeze_time_s, immobile, tracking_ratio)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (result.run_id, w.well_label, w.group, w.dose, int(w.is_control), w.mean_speed_mm_s,
                 w.max_speed_mm_s, w.distance_mm, w.freeze_time_s, int(w.immobile), w.tracking_ratio)
                for w in result.wells
            ],
        )
        conn.execute(
            """
            UPDATE analysis_runs
            SET status = ?, progress = 1, stage = 'tamamlandi', warnings_json = ?,
                artifacts_dir = COALESCE(?, artifacts_dir), processing_time_s = ?,
                finished_at = datetime('now')
            WHERE run_id = ?
            """,
            (
                RunStatus.DONE.value,
                json.dumps([w.to_dict() for w in result.warnings], ensure_ascii=False),
                result.artifacts_dir,
                result.processing_time_s,
                result.run_id,
            ),
        )


def load_result(run_id: str, db_path: str | Path | None = None) -> AnalysisResult | None:
    """Kaydedilmiş bir run'ı AnalysisResult olarak yükler (sayısal sonuçlar; diziler artifacts_dir'de).

    Run bulunamazsa None döner. Hata durumundaki run'lar da yüklenir (status=FAILED, error dolu).
    """
    with connect(db_path) as conn:
        run = conn.execute(
            """
            SELECT r.*, v.meta_json, v.analysis_type
            FROM analysis_runs r JOIN videos v ON v.id = r.video_id
            WHERE r.run_id = ?
            """,
            (run_id,),
        ).fetchone()
        if run is None:
            return None
        heart_row = conn.execute("SELECT * FROM heart_results WHERE run_id = ?", (run_id,)).fetchone()
        well_rows = conn.execute(
            "SELECT * FROM well_results WHERE run_id = ? ORDER BY well_label", (run_id,)
        ).fetchall()

    heart = None
    if heart_row is not None:
        h = dict(heart_row)
        heart = HeartMetrics(**{k: h[k] for k in HEART_DB_FIELDS if k in h})
        if heart.roi_source is None:
            heart.roi_source = ""

    wells = [
        LocomotionMetrics(
            well_label=r["well_label"],
            mean_speed_mm_s=r["mean_speed_mm_s"],
            max_speed_mm_s=r["max_speed_mm_s"],
            distance_mm=r["distance_mm"],
            freeze_time_s=r["freeze_time_s"],
            immobile=bool(r["immobile"]),
            tracking_ratio=r["tracking_ratio"],
            group=r["group_name"],
            dose=r["dose"],
            is_control=bool(r["is_control"]),
        )
        for r in well_rows
    ]

    return AnalysisResult(
        run_id=run["run_id"],
        analysis_type=AnalysisType(run["analysis_type"]),
        meta=ExperimentMeta.from_dict(json.loads(run["meta_json"])),
        status=RunStatus(run["status"]),
        video_id=run["video_id"],
        heart=heart,
        wells=wells,
        warnings=[AnalysisWarning.from_dict(w) for w in json.loads(run["warnings_json"] or "[]")],
        artifacts_dir=run["artifacts_dir"],
        processing_time_s=run["processing_time_s"],
        error=run["error"],
    )


# ---------------------------------------------------------------------------
# Deney geçmişi
# ---------------------------------------------------------------------------


def list_history(
    *,
    analysis_type: AnalysisType | None = None,
    series_name: str | None = None,
    substance: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    status: RunStatus | None = None,
    limit: int = 500,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Run'ları en yeniden eskiye listeler. Tarihler 'YYYY-MM-DD' biçimindedir (dahil).

    Her satır: run_id, started_at, status, stage, error, analysis_type, series, substance, dose,
    is_control, original_name, bpm, reliability, well_count, mean_speed_mm_s (kuyucuk ortalaması).
    """
    where: list[str] = []
    params: list[Any] = []
    if analysis_type is not None:
        where.append("v.analysis_type = ?")
        params.append(analysis_type.value)
    if series_name:
        where.append("s.name = ?")
        params.append(series_name)
    if substance:
        where.append("v.substance LIKE ?")
        params.append(f"%{substance}%")
    if date_from:
        where.append("date(r.started_at) >= date(?)")
        params.append(date_from)
    if date_to:
        where.append("date(r.started_at) <= date(?)")
        params.append(date_to)
    if status is not None:
        where.append("r.status = ?")
        params.append(status.value)
    where_sql = f"WHERE {' AND '.join(where)}" if where else ""
    params.append(int(limit))

    sql = f"""
        SELECT r.run_id, r.started_at, r.finished_at, r.status, r.stage, r.error,
               r.processing_time_s,
               v.id AS video_id, v.analysis_type, s.name AS series, v.substance, v.dose, v.dose_unit,
               v.is_control, v.temperature_c, v.original_name, v.fps, v.duration_s, v.is_vfr,
               h.bpm, h.beat_count, h.reliability,
               (SELECT COUNT(*) FROM well_results w WHERE w.run_id = r.run_id) AS well_count,
               (SELECT AVG(w.mean_speed_mm_s) FROM well_results w WHERE w.run_id = r.run_id) AS mean_speed_mm_s
        FROM analysis_runs r
        JOIN videos v ON v.id = r.video_id
        LEFT JOIN series s ON s.id = v.series_id
        LEFT JOIN heart_results h ON h.run_id = r.run_id
        {where_sql}
        ORDER BY r.started_at DESC, r.rowid DESC
        LIMIT ?
    """
    with connect(db_path) as conn:
        return [dict(row) for row in conn.execute(sql, params)]
