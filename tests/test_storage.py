"""Veritabanı testleri: kayıt-geri yükleme, durum geçişleri, filtreler ve eski şemadan geçiş.

Sorumlu: Ali
"""

from __future__ import annotations

import sqlite3

import pytest

from daphniavision.schemas import (
    WELL_LABELS,
    AnalysisResult,
    AnalysisType,
    AnalysisWarning,
    ExperimentMeta,
    HeartMetrics,
    LocomotionMetrics,
    RunStatus,
    VideoInfo,
    WellAssignment,
)
from daphniavision.storage import db


@pytest.fixture
def dbp(tmp_path):
    path = tmp_path / "t.db"
    db.init_db(path)
    return path


def _heart_run(dbp, substance="kafein", series="S1"):
    meta = ExperimentMeta(AnalysisType.HEART, substance, series_name=series, dose=5.0)
    vid = db.add_video(meta, "v.mp4", "v.mp4", db_path=dbp)
    run_id = db.create_run(vid, db_path=dbp)
    return meta, vid, run_id


def test_heart_result_roundtrip(dbp):
    meta, vid, run_id = _heart_run(dbp)
    heart = HeartMetrics(bpm=240.0, beat_count=80, ibi_cv=0.05, reliability=0.8, bpm_peaks=239.0,
                         peak_freq_hz=4.0, duration_s=20.0, snr=12.0, roi_source="manual", bpm_fft=240.0)
    db.save_result(AnalysisResult(run_id, AnalysisType.HEART, meta, video_id=vid, heart=heart,
                                  warnings=[AnalysisWarning("x", "uyarı")]), db_path=dbp)
    loaded = db.load_result(run_id, dbp)
    assert loaded.heart == heart
    assert loaded.status is RunStatus.DONE
    assert loaded.warnings[0].code == "x"
    assert loaded.meta == meta


def test_swimming_result_roundtrip(dbp):
    plate = {w: WellAssignment(group="g", dose=1.0) for w in WELL_LABELS}
    meta = ExperimentMeta(AnalysisType.SWIMMING, "etanol", plate_map=plate)
    vid = db.add_video(meta, "p.mp4", db_path=dbp)
    run_id = db.create_run(vid, db_path=dbp)
    wells = [LocomotionMetrics(w, 1.0, 2.0, 50.0, 3.0, False, 0.9, group="g", dose=1.0) for w in WELL_LABELS]
    db.save_result(AnalysisResult(run_id, AnalysisType.SWIMMING, meta, video_id=vid, wells=wells), db_path=dbp)
    loaded = db.load_result(run_id, dbp)
    assert len(loaded.wells) == 24 and loaded.meta.plate_map["D6"].dose == 1.0


def test_run_status_transitions_and_failure(dbp):
    _, _, run_id = _heart_run(dbp)
    db.update_run(run_id, status=RunStatus.RUNNING, stage="on_isleme", progress=0.2, db_path=dbp)
    assert db.get_run(run_id, dbp)["stage"] == "on_isleme"
    db.update_run(run_id, status=RunStatus.FAILED, error="bozuk video", db_path=dbp)
    run = db.get_run(run_id, dbp)
    assert run["status"] == "hata" and run["error"] == "bozuk video" and run["finished_at"]
    assert db.load_result(run_id, dbp).status is RunStatus.FAILED


def test_history_filters(dbp):
    _heart_run(dbp, "kafein", "S1")
    _heart_run(dbp, "etanol", "S2")
    assert len(db.list_history(db_path=dbp)) == 2
    assert len(db.list_history(substance="kaf", db_path=dbp)) == 1
    assert len(db.list_history(series_name="S2", db_path=dbp)) == 1
    assert db.list_history(analysis_type=AnalysisType.SWIMMING, db_path=dbp) == []
    assert db.list_series(dbp) == ["S1", "S2"]


def test_update_video_info(dbp):
    _, vid, _ = _heart_run(dbp)
    db.update_video_info(vid, VideoInfo("v.mp4", 59.94, 1200, 20.0, 1920, 1080, codec="h264", is_vfr=True), dbp)
    row = db.get_video(vid, dbp)
    assert row["fps"] == pytest.approx(59.94) and row["is_vfr"] == 1 and row["width"] == 1920


def test_migration_adds_missing_columns(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:  # eski şema (ilk sürüm): video bilgisi ve yeni kalp sütunları yok
        conn.execute("CREATE TABLE heart_results (run_id TEXT PRIMARY KEY, bpm REAL, beat_count INTEGER,"
                     " ibi_mean_s REAL, ibi_sd_s REAL, ibi_cv REAL, rmssd_s REAL, pause_count INTEGER,"
                     " reliability REAL, method TEXT NOT NULL DEFAULT '')")
        conn.execute("CREATE TABLE videos (id INTEGER PRIMARY KEY, series_id INTEGER, analysis_type TEXT,"
                     " file_path TEXT, substance TEXT, meta_json TEXT)")
    db.init_db(path)
    with sqlite3.connect(path) as conn:
        heart_cols = {r[1] for r in conn.execute("PRAGMA table_info(heart_results)")}
        video_cols = {r[1] for r in conn.execute("PRAGMA table_info(videos)")}
    assert {"bpm_peaks", "roi_source", "snr"} <= heart_cols
    assert {"fps", "is_vfr"} <= video_cols
