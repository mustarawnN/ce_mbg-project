-- Veritabanı tablo şeması (SQLite).
-- series         : deney serileri
-- videos         : yüklenen videolar, analiz türü (yuzme/kalp) ve deney bilgileri (madde, doz, sıcaklık, yaş, bekleme süresi...)
-- analysis_runs  : her analiz çalıştırması (run); iş durumu, ilerleme, hata, elle düzeltmeler, artefakt klasörü.
--                  Aynı video yeniden analiz edilirse yeni bir run açılır; eski sonuç silinmez.
-- heart_results  : kalp analizi sonuçları, run başına bir satır (BPM, atım sayısı, ritim metrikleri, güvenilirlik)
-- well_results   : yüzme analizi sonuçları, run ve kuyucuk başına bir satır
--                  (kuyucuk etiketi, grup/doz, hız, mesafe, donma süresi, hareketsizlik, takip oranı)
-- manual_counts  : doğrulama için MBG ekibinin elle saydığı atımlar
-- manual_tracks  : doğrulama için elle işaretlenmiş kuyucuk koordinatları (yer gerçeği)
-- Tüm CREATE komutları IF NOT EXISTS'tir; db.init_db() güvenle tekrar çalıştırılabilir.
-- Var olan bir veritabanına sonradan eklenen sütunlar db.py içindeki _ADDED_COLUMNS ile ALTER TABLE yapılır;
-- buraya sütun eklerseniz oraya da ekleyin.
-- Sorumlu: Ali

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS series (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL UNIQUE,
    created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS videos (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    series_id       INTEGER REFERENCES series(id) ON DELETE SET NULL,
    analysis_type   TEXT    NOT NULL CHECK (analysis_type IN ('yuzme', 'kalp')),
    file_path       TEXT    NOT NULL,
    original_name   TEXT    NOT NULL DEFAULT '',
    substance       TEXT    NOT NULL DEFAULT '',
    dose            REAL,
    dose_unit       TEXT    NOT NULL DEFAULT 'mg/L',
    is_control      INTEGER NOT NULL DEFAULT 0,
    temperature_c   REAL,
    age_days        REAL,
    body_length_mm  REAL,
    fixation_method TEXT    NOT NULL DEFAULT '',
    wait_time_min   REAL,
    notes           TEXT    NOT NULL DEFAULT '',
    meta_json       TEXT    NOT NULL,           -- ExperimentMeta.to_dict() (plaka şeması dahil)
    -- Video bilgisi (ön işlemede ffprobe ile doldurulur; koşul farkı uyarıları ve geçmiş için)
    fps             REAL,
    duration_s      REAL,
    width           INTEGER,
    height          INTEGER,
    codec           TEXT,
    is_vfr          INTEGER,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_videos_series    ON videos(series_id);
CREATE INDEX IF NOT EXISTS idx_videos_substance ON videos(substance);

CREATE TABLE IF NOT EXISTS analysis_runs (
    run_id          TEXT    PRIMARY KEY,        -- uuid4 hex
    video_id        INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    status          TEXT    NOT NULL DEFAULT 'beklemede'
                            CHECK (status IN ('beklemede', 'calisiyor', 'tamamlandi', 'hata')),
    stage           TEXT    NOT NULL DEFAULT '',
    progress        REAL    NOT NULL DEFAULT 0,
    error           TEXT,
    overrides_json  TEXT    NOT NULL DEFAULT '{}',
    warnings_json   TEXT    NOT NULL DEFAULT '[]',
    artifacts_dir   TEXT,
    processing_time_s REAL,
    started_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    finished_at     TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_video  ON analysis_runs(video_id);
CREATE INDEX IF NOT EXISTS idx_runs_status ON analysis_runs(status);

CREATE TABLE IF NOT EXISTS heart_results (
    run_id       TEXT    PRIMARY KEY REFERENCES analysis_runs(run_id) ON DELETE CASCADE,
    bpm          REAL,
    beat_count   INTEGER,
    ibi_mean_s   REAL,
    ibi_sd_s     REAL,
    ibi_cv       REAL,
    rmssd_s      REAL,
    pause_count  INTEGER,
    reliability  REAL,
    method       TEXT    NOT NULL DEFAULT '',
    bpm_fft              REAL,              -- FFT ile BPM (bpm ile aynı)
    bpm_peaks            REAL,              -- tepe sayımından BPM
    duration_s           REAL,              -- analiz edilen süre
    peak_freq_hz         REAL,
    snr                  REAL,
    roi_source           TEXT NOT NULL DEFAULT '',
    missed_beat_count    INTEGER NOT NULL DEFAULT 0   -- sinyalde göründüğü hâlde sayılamayan atım
    -- HeartMetrics.beat_times ve warnings burada tutulmaz (artifacts.npz / analysis_runs.warnings_json)
);

CREATE TABLE IF NOT EXISTS well_results (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id           TEXT    NOT NULL REFERENCES analysis_runs(run_id) ON DELETE CASCADE,
    well_label       TEXT    NOT NULL,
    group_name       TEXT    NOT NULL DEFAULT '',
    dose             REAL,
    is_control       INTEGER NOT NULL DEFAULT 0,
    mean_speed_mm_s  REAL,
    max_speed_mm_s   REAL,
    distance_mm      REAL,
    freeze_time_s    REAL,
    immobile         INTEGER NOT NULL DEFAULT 0,
    tracking_ratio   REAL,
    UNIQUE (run_id, well_label)
);
CREATE INDEX IF NOT EXISTS idx_wells_run ON well_results(run_id);

-- Elle sayım: BPM saklanmaz; betik atim_sayisi / (bitis_s - baslangic_s) * 60 ile hesaplar.
CREATE TABLE IF NOT EXISTS manual_counts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id     INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    counter_name TEXT    NOT NULL DEFAULT '',
    start_s      REAL    NOT NULL,
    end_s        REAL    NOT NULL CHECK (end_s > start_s),
    beat_count   INTEGER NOT NULL CHECK (beat_count >= 0),
    note         TEXT    NOT NULL DEFAULT '',
    created_at   TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS manual_tracks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id    INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    well_label  TEXT    NOT NULL,
    frame_idx   INTEGER NOT NULL,
    t_s         REAL,
    x           REAL    NOT NULL,
    y           REAL    NOT NULL,
    annotator   TEXT    NOT NULL DEFAULT '',
    UNIQUE (video_id, well_label, frame_idx, annotator)
);
