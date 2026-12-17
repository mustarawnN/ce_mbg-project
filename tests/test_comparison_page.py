# Karşılaştırma sayfası testleri: grafik yardımcıları (analysis/display.py) ve sayfanın kendisi
# (app/pages/4_Karsilastirma.py, Streamlit'in AppTest aracıyla, tarayıcı açmadan).
# Sayfa testleri sahte kalp sonuçlarını doğrudan geçici veritabanına yazar (analiz çalıştırmadan).
# Sorumlu: Vahit

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from daphniavision import config
from daphniavision.analysis.display import (
    comparison_table,
    dose_response_figure,
    group_figure,
    summary_csv,
)
from daphniavision.analysis.stats import Measurement, group_comparison
from daphniavision.schemas import AnalysisResult, AnalysisType, ExperimentMeta, HeartMetrics, RunStatus
from daphniavision.storage import db

PAGE = str(Path(__file__).resolve().parents[1] / "app" / "pages" / "4_Karsilastirma.py")


def _comparison(with_curve=False):
    if with_curve:
        groups = {}
        for dose in (0.0, 1.0, 3.0, 10.0, 30.0):
            name = "kontrol" if dose == 0 else f"kafein {dose:g}"
            mean = 60.0 - 30.0 * dose / (dose + 10.0)
            groups[(name, None if dose == 0 else dose)] = [mean - 1, mean, mean + 1]
    else:
        groups = {("kontrol", None): [60.0, 61.0, 59.0], ("kafein 25", 25.0): [70.0, 71.0, 69.0]}
    rows = [Measurement(f"{n}_{i}", n, d, n == "kontrol", v)
            for (n, d), values in groups.items() for i, v in enumerate(values)]
    return group_comparison(rows)


# ---------------------------------------------------------------------------
# Grafikler ve tablo — analysis/display.py
# ---------------------------------------------------------------------------

def test_group_figure_has_one_bar_per_group():
    figure = group_figure(_comparison())
    assert isinstance(figure, go.Figure)
    bar = figure.data[0]
    assert list(bar.x) == ["kontrol", "kafein 25"]
    assert bar.y == pytest.approx((60.0, 70.0))
    assert bar.error_y.array is not None                      # standart sapma çubukları


def test_group_figure_axis_is_labelled_with_the_metric():
    figure = group_figure(_comparison(), metric_label="Kalp hızı (BPM)")
    assert "BPM" in figure.layout.yaxis.title.text


def test_dose_response_figure_shows_points_and_the_curve():
    figure = dose_response_figure(_comparison(with_curve=True))
    assert figure is not None
    kinds = {trace.mode for trace in figure.data}
    assert "markers" in kinds and "lines" in kinds
    assert figure.layout.xaxis.type == "log"


def test_ec50_line_does_not_stretch_the_log_axis():
    # Plotly log eksende dikey çizgiyi LOG değeriyle ister; EC50 doğrudan verilirse eksen
    # 10^32'ye kadar uzuyor ve eğri görünmez oluyordu.
    comparison = _comparison(with_curve=True)
    figure = dose_response_figure(comparison)
    ec50_line = [t for t in figure.data if t.mode == "lines" and len(t.x) == 2][0]
    assert list(ec50_line.x) == pytest.approx([comparison.ec50, comparison.ec50])
    assert not figure.layout.shapes                        # şekil kullanılmaz (eksen bozuluyordu)
    assert max(comparison.curve_doses) < 10 ** 4           # eğri ekseni makul aralıkta


def test_no_dose_response_figure_without_a_curve():
    assert dose_response_figure(_comparison()) is None


def test_comparison_table_rows_are_readable():
    rows = comparison_table(_comparison())
    assert [r["Grup"] for r in rows] == ["kontrol", "kafein 25"]
    assert rows[0]["n"] == 3
    assert rows[0]["Kontrole göre"] == "—"                    # kontrolün kendisi
    assert "%" in rows[1]["Kontrole göre"]
    assert "," in rows[0]["Ortalama"]                         # Türkçe ondalık virgül


def test_summary_csv_can_be_opened_in_excel():
    text = summary_csv(_comparison())
    lines = text.strip().splitlines()
    assert lines[0].startswith("grup")
    assert len(lines) == 3
    assert "60.0" in lines[1] or "60" in lines[1]             # CSV'de nokta (Excel/analiz için)


# ---------------------------------------------------------------------------
# Sayfa — app/pages/4_Karsilastirma.py
# ---------------------------------------------------------------------------

@pytest.fixture
def series_in_db(tmp_path, monkeypatch):
    """Geçici veritabanına bir seri kalp sonucu yazar: kontrol + iki doz."""
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    db.init_db()
    plan = [("kontrol", None, True, [60.0, 61.0, 59.0]),
            ("kafein", 10.0, False, [70.0, 71.0, 69.0]),
            ("kafein", 50.0, False, [85.0, 86.0, 84.0])]
    for substance, dose, is_control, values in plan:
        for index, bpm in enumerate(values):
            meta = ExperimentMeta(analysis_type=AnalysisType.HEART,
                                  substance="" if is_control else substance,
                                  series_name="Seri A", dose=dose, is_control=is_control,
                                  temperature_c=22.0)
            name = f"{substance}_{dose or 0:g}_{index}.mp4"
            video_id = db.add_video(meta, tmp_path / name, name)
            run_id = db.create_run(video_id, None)
            db.save_result(AnalysisResult(
                run_id=run_id, analysis_type=AnalysisType.HEART, video_id=video_id, meta=meta,
                status=RunStatus.DONE,
                heart=HeartMetrics(bpm=bpm, beat_count=int(bpm), reliability=0.9,
                                   method="mean_intensity", duration_s=60.0),
            ))
            db.update_run(run_id, status=RunStatus.DONE, progress=1.0)
    return tmp_path


def _run_page(**kwargs):
    app = AppTest.from_file(PAGE, default_timeout=60)
    app.run()
    return app


def test_page_without_results_explains_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "bos.db")
    db.init_db()
    app = _run_page()
    assert not app.exception
    messages = [m.value for m in app.info] + [m.value for m in app.warning]
    assert any("analiz" in (m or "").lower() for m in messages)


def test_page_shows_a_group_table_and_chart(series_in_db):
    app = _run_page()
    assert not app.exception
    assert len(app.dataframe) >= 1                            # grup tablosu
    assert len(app.get("plotly_chart")) >= 1                  # grup grafiği
    table = app.dataframe[0].value
    groups = list(table["Grup"]) if hasattr(table, "columns") else [r["Grup"] for r in table]
    assert any("kontrol" in str(g).lower() for g in groups)


def test_page_reports_the_statistical_test(series_in_db):
    app = _run_page()
    text = " ".join([str(m.value) for m in app.markdown] + [str(m.label) for m in app.metric])
    assert "p =" in text or "p <" in text


def test_page_offers_the_summary_as_csv(series_in_db):
    app = _run_page()
    labels = [b.label for b in app.get("download_button")]
    assert any("CSV" in label for label in labels)


def test_page_offers_the_series_report_as_pdf(series_in_db):
    app = _run_page()
    labels = [b.label for b in app.get("download_button")]
    assert any("PDF" in label for label in labels)
