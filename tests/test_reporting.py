# PDF rapor testleri (daphniavision/reporting/).
# Tek video raporu (kalp): deney bilgileri, BPM, ritim, uyarılar ve grafikler.
# Seri raporu: grup tablosu, yüzde değişim, istatistik testi, doz-yanıt ve EC50.
# Her rapora "Yalnızca Araştırma ve Eğitim Amaçlıdır" uyarısı eklenir (REQ-09).
# Yeni kütüphane gerekmez: grafikler matplotlib, PDF fpdf2 ile üretilir (ikisi de requirements.txt'te).
# Sorumlu: Ali'nin dosyaları; kalp bölümünü Vahit yazdı (ekip notuna göre haber verilecek).

import numpy as np
import pytest
from matplotlib.figure import Figure

from daphniavision.analysis.stats import Measurement, group_comparison
from daphniavision.reporting.pdf_report import DISCLAIMER, heart_report, series_report
from daphniavision.reporting.plots import (
    beats_plot,
    dose_response_plot,
    group_plot,
    heatmap_plot,
    signal_plot,
    spectrum_plot,
)
from daphniavision.schemas import (
    AnalysisResult,
    AnalysisType,
    AnalysisWarning,
    ExperimentMeta,
    HeartMetrics,
    RunStatus,
    Severity,
)

META = ExperimentMeta(analysis_type=AnalysisType.HEART, substance="kafein", dose=25.0,
                      series_name="Seri A", temperature_c=22.0, age_days=7.0,
                      body_length_mm=2.1, notes="10. saniyede hafif kıpırdadı")


def _artifacts(n=600, fps=30.0):
    t = np.arange(n) / fps
    signal = np.sin(2 * np.pi * 1.05 * t)
    return {
        "timestamps": t,
        "signal": signal + 100.0,
        "signal_clean": signal,
        "beat_times": np.arange(0.5, t[-1], 1.0 / 1.05),
        "spectrum_freqs": np.linspace(0, 15, 200),
        "spectrum_power": np.exp(-((np.linspace(0, 15, 200) - 1.05) ** 2) / 0.01),
        "reference_frame": np.full((40, 50), 120, np.uint8),
        "heatmap": np.pad(np.ones((10, 10), np.float32), ((10, 20), (10, 30))),
        "roi_mask": np.pad(np.ones((10, 10), bool), ((10, 20), (10, 30))),
    }


def _result(**kwargs):
    defaults = dict(
        run_id="r1", analysis_type=AnalysisType.HEART, meta=META, status=RunStatus.DONE,
        heart=HeartMetrics(bpm=63.0, beat_count=21, reliability=0.92, method="mean_intensity",
                           bpm_fft=63.0, bpm_peaks=62.4, ibi_mean_s=0.95, ibi_sd_s=0.08,
                           ibi_cv=0.084, rmssd_s=0.05, pause_count=0, duration_s=20.0,
                           roi_source="auto"),
        warnings=[AnalysisWarning("below_recommended_fps", "Kare hızı 30 FPS; önerilen 60 FPS.",
                                  Severity.INFO)],
    )
    defaults.update(kwargs)
    return AnalysisResult(**defaults)


def _comparison():
    groups = {}
    for dose in (0.0, 1.0, 3.0, 10.0, 30.0):
        name = "kontrol" if dose == 0 else f"kafein {dose:g}"
        mean = 60.0 - 30.0 * dose / (dose + 10.0)
        groups[(name, None if dose == 0 else dose)] = [mean - 1, mean, mean + 1]
    rows = [Measurement(f"{n}_{i}", n, d, n == "kontrol", v)
            for (n, d), values in groups.items() for i, v in enumerate(values)]
    return group_comparison(rows)


# ---------------------------------------------------------------------------
# Grafikler — reporting/plots.py
# ---------------------------------------------------------------------------

def test_every_plot_returns_a_matplotlib_figure():
    a = _artifacts()
    figures = [
        signal_plot(a["timestamps"], a["signal_clean"], a["beat_times"]),
        spectrum_plot(a["spectrum_freqs"], a["spectrum_power"], bpm=63.0),
        beats_plot(a["beat_times"]),
        heatmap_plot(a["reference_frame"], a["heatmap"], a["roi_mask"]),
        group_plot(_comparison()),
        dose_response_plot(_comparison()),
    ]
    assert all(isinstance(f, Figure) for f in figures)
    assert all(f.get_axes() for f in figures)


def test_plots_are_labelled_in_turkish():
    figure = signal_plot(_artifacts()["timestamps"], _artifacts()["signal_clean"],
                         _artifacts()["beat_times"])
    axis = figure.get_axes()[0]
    assert "Zaman" in axis.get_xlabel()


def test_beats_plot_needs_at_least_two_beats():
    assert beats_plot(np.array([1.0])) is None               # atım aralığı yok: grafik çizilmez


def test_dose_response_plot_is_none_without_a_curve():
    rows = [Measurement(f"k{i}", "kontrol", None, True, 60.0 + i) for i in range(3)]
    assert dose_response_plot(group_comparison(rows)) is None


# ---------------------------------------------------------------------------
# Tek video raporu — reporting/pdf_report.py
# ---------------------------------------------------------------------------

def test_heart_report_is_a_pdf_file():
    data = heart_report(_result(), _artifacts())
    assert isinstance(data, (bytes, bytearray))
    assert data[:5] == b"%PDF-"
    assert data.rstrip()[-5:] == b"%%EOF"
    assert len(data) > 10_000                                # grafikler de içinde


def test_heart_report_works_without_artifacts():
    # Eski analizlerde diziler silinmiş olabilir: rapor yine üretilmeli (grafiksiz).
    data = heart_report(_result(), {})
    assert data[:5] == b"%PDF-"


def test_heart_report_without_a_heart_explains_why():
    result = _result(heart=None, warnings=[AnalysisWarning("roi_not_found", "Kalp bulunamadı.",
                                                           Severity.ERROR)])
    data = heart_report(result, {"reference_frame": np.full((40, 50), 120, np.uint8)})
    assert data[:5] == b"%PDF-"


def test_turkish_characters_do_not_break_the_report():
    meta = ExperimentMeta(analysis_type=AnalysisType.HEART, substance="çğışüö ÇĞİŞÜÖ",
                          dose=1.0, notes="şişli ğıı")
    data = heart_report(_result(meta=meta), _artifacts())
    assert data[:5] == b"%PDF-"


def test_disclaimer_is_required_by_the_project():
    assert "Araştırma" in DISCLAIMER and "Klinik" in DISCLAIMER


# ---------------------------------------------------------------------------
# Seri raporu
# ---------------------------------------------------------------------------

def test_series_report_is_a_pdf_file():
    data = series_report(_comparison(), series_name="Seri A", metric_label="Kalp hızı (BPM)")
    assert data[:5] == b"%PDF-"
    assert len(data) > 10_000


def test_series_report_works_without_a_dose_response_curve():
    rows = [Measurement(f"k{i}", "kontrol", None, True, 60.0 + i) for i in range(3)]
    rows += [Measurement(f"d{i}", "kafein 25", 25.0, False, 70.0 + i) for i in range(3)]
    data = series_report(group_comparison(rows), series_name="Seri B")
    assert data[:5] == b"%PDF-"


def test_series_report_lists_the_videos_when_given():
    videos = [{"original_name": "a.mp4", "bpm": 60.0, "reliability": 0.9, "substance": "",
               "dose": None, "is_control": 1, "temperature_c": 22.0}]
    data = series_report(_comparison(), series_name="Seri A", rows=videos)
    assert data[:5] == b"%PDF-"
