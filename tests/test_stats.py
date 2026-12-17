# İstatistik testleri: kontrole göre yüzde değişim, grup karşılaştırma testi ve
# bilinen parametrelerle üretilmiş sentetik doz-yanıt verisinden EC50'nin doğru bulunması.
# Sorumlu: Vahit

import numpy as np
import pytest

from daphniavision.analysis.dose_response import DoseResponseFit, fit_dose_response, hill
from daphniavision.analysis.stats import (
    Measurement,
    compare_groups,
    condition_warnings,
    group_comparison,
    measurements_from_history,
    percent_change,
)
from daphniavision.schemas import GroupComparison, Severity


def _measurements(groups: dict[tuple[str, float | None], list[float]], control=None):
    """{(grup adı, doz): değerler} -> Measurement listesi."""
    rows = []
    for (name, dose), values in groups.items():
        for i, value in enumerate(values):
            rows.append(Measurement(subject=f"{name}_{i}", group=name, dose=dose,
                                    is_control=(name == (control or "kontrol")), value=value))
    return rows


# ---------------------------------------------------------------------------
# Yüzde değişim
# ---------------------------------------------------------------------------

def test_percent_change_against_control():
    assert percent_change(45.0, 60.0) == pytest.approx(-25.0)     # kontrol 60, doz 45 -> %25 düşüş
    assert percent_change(66.0, 60.0) == pytest.approx(10.0)


def test_percent_change_without_control_is_none():
    assert percent_change(45.0, 0.0) is None
    assert percent_change(45.0, None) is None


# ---------------------------------------------------------------------------
# Grup özeti ve karşılaştırma
# ---------------------------------------------------------------------------

def test_group_comparison_summarizes_each_group():
    rows = _measurements({
        ("kontrol", None): [60.0, 62.0, 58.0, 61.0, 59.0],
        ("kafein 25", 25.0): [70.0, 72.0, 68.0, 71.0, 69.0],
    })
    result = group_comparison(rows, metric="bpm")
    assert isinstance(result, GroupComparison)
    assert result.metric == "bpm" and result.unit_of_observation == "video"
    control, dosed = result.groups
    assert control.is_control and control.n == 5
    assert control.mean == pytest.approx(60.0)
    assert control.sd == pytest.approx(np.std([60, 62, 58, 61, 59], ddof=1))
    assert control.pct_change_vs_control is None                  # kontrolün kendisi
    assert dosed.dose == 25.0 and dosed.pct_change_vs_control == pytest.approx(16.67, abs=0.1)


def test_groups_are_ordered_control_first_then_by_dose():
    rows = _measurements({
        ("yüksek", 100.0): [80.0, 82.0],
        ("kontrol", None): [60.0, 61.0],
        ("düşük", 10.0): [65.0, 66.0],
    })
    assert [g.group for g in group_comparison(rows).groups] == ["kontrol", "düşük", "yüksek"]


def test_clearly_different_groups_give_a_small_p_value():
    rows = _measurements({
        ("kontrol", None): [60.0, 61.0, 59.0, 60.5, 59.5, 60.2],
        ("kafein 25", 25.0): [80.0, 81.0, 79.0, 80.5, 79.5, 80.2],
    })
    result = group_comparison(rows)
    assert result.p_value is not None and result.p_value < 0.01
    assert result.test_name


def test_similar_groups_give_a_large_p_value():
    rows = _measurements({
        ("kontrol", None): [60.0, 61.0, 59.0, 60.5, 59.5, 60.2, 60.8, 59.8],
        ("kafein 25", 25.0): [60.3, 60.9, 59.2, 60.6, 59.6, 60.1, 60.7, 59.9],
    })
    assert group_comparison(rows).p_value > 0.05


def test_small_groups_use_the_rank_test():
    # 5'ten az ölçümde normal dağılım varsayılamaz: Kruskal-Wallis / Mann-Whitney kullanılır.
    rows = _measurements({("kontrol", None): [60.0, 61.0, 59.0],
                          ("kafein", 25.0): [80.0, 81.0, 79.0]})
    assert "Kruskal" in group_comparison(rows).test_name or "Mann" in group_comparison(rows).test_name


def test_a_single_group_has_no_test():
    result = group_comparison(_measurements({("kontrol", None): [60.0, 61.0, 59.0]}))
    assert result.p_value is None
    assert any(w.code == "single_group" for w in result.warnings)


def test_each_dose_group_is_compared_with_the_control():
    rows = _measurements({
        ("kontrol", None): [60.0, 61.0, 59.0, 60.5, 59.5],
        ("düşük", 10.0): [61.0, 60.0, 62.0, 60.5, 61.5],
        ("yüksek", 100.0): [85.0, 86.0, 84.0, 85.5, 84.5],
    })
    result = group_comparison(rows)
    by_name = {g.group: g for g in result.groups}
    assert by_name["yüksek"].p_vs_control < 0.05                  # belirgin fark
    assert by_name["düşük"].p_vs_control > 0.05                   # fark yok
    assert by_name["kontrol"].p_vs_control is None


def test_comparison_without_a_control_warns():
    rows = _measurements({("düşük", 10.0): [60.0, 61.0], ("yüksek", 100.0): [80.0, 81.0]},
                         control="yok")
    result = group_comparison(rows)
    assert any(w.code == "no_control" for w in result.warnings)
    assert all(g.pct_change_vs_control is None for g in result.groups)


def test_compare_groups_returns_name_and_p_value():
    name, p = compare_groups([[60.0, 61.0, 59.0, 60.5, 61.5, 60.2],
                              [80.0, 81.0, 79.0, 80.5, 79.5, 80.2]])
    assert isinstance(name, str) and name
    assert p < 0.01


# ---------------------------------------------------------------------------
# Koşul farkı uyarıları
# ---------------------------------------------------------------------------

def test_warns_when_temperature_differs_between_videos():
    rows = [
        {"original_name": "a.mp4", "temperature_c": 22.0, "fps": 30.0, "duration_s": 60.0},
        {"original_name": "b.mp4", "temperature_c": 26.0, "fps": 30.0, "duration_s": 60.0},
    ]
    warnings = condition_warnings(rows)
    assert any(w.code == "temperature_differs" for w in warnings)
    assert any("22" in w.message and "26" in w.message for w in warnings)


def test_warns_when_frame_rate_or_length_differs():
    rows = [
        {"original_name": "a.mp4", "temperature_c": 22.0, "fps": 30.0, "duration_s": 60.0},
        {"original_name": "b.mp4", "temperature_c": 22.0, "fps": 60.0, "duration_s": 20.0},
    ]
    codes = {w.code for w in condition_warnings(rows)}
    assert "fps_differs" in codes and "duration_differs" in codes


def test_no_warning_when_conditions_match():
    rows = [{"original_name": f"{i}.mp4", "temperature_c": 22.0, "fps": 30.0, "duration_s": 60.0}
            for i in range(3)]
    assert condition_warnings(rows) == []


def test_condition_warnings_are_informational():
    rows = [{"original_name": "a.mp4", "temperature_c": 22.0}, {"original_name": "b.mp4", "temperature_c": 26.0}]
    assert all(w.severity is Severity.WARNING or w.severity is Severity.INFO
               for w in condition_warnings(rows))


# ---------------------------------------------------------------------------
# Veritabanı satırlarından ölçüm listesi
# ---------------------------------------------------------------------------

def test_measurements_are_read_from_history_rows():
    rows = [
        {"run_id": "r1", "original_name": "k1.mp4", "substance": "", "dose": None, "is_control": 1,
         "bpm": 60.0, "reliability": 0.9},
        {"run_id": "r2", "original_name": "d1.mp4", "substance": "kafein", "dose": 25.0,
         "is_control": 0, "bpm": 70.0, "reliability": 0.8},
        {"run_id": "r3", "original_name": "bos.mp4", "substance": "kafein", "dose": 25.0,
         "is_control": 0, "bpm": None, "reliability": None},          # sonucu olmayan analiz atlanır
    ]
    measurements = measurements_from_history(rows, metric="bpm")
    assert len(measurements) == 2
    assert measurements[0].is_control and measurements[0].value == 60.0
    assert measurements[1].group == "kafein 25,0 mg/L" or "kafein" in measurements[1].group


def test_unreliable_results_can_be_left_out():
    rows = [
        {"run_id": "r1", "original_name": "a.mp4", "substance": "", "dose": None, "is_control": 1,
         "bpm": 60.0, "reliability": 0.9},
        {"run_id": "r2", "original_name": "b.mp4", "substance": "", "dose": None, "is_control": 1,
         "bpm": 540.0, "reliability": 0.1},
    ]
    assert len(measurements_from_history(rows, min_reliability=0.5)) == 1


# ---------------------------------------------------------------------------
# Doz-yanıt eğrisi ve EC50
# ---------------------------------------------------------------------------

def test_hill_curve_is_half_way_at_ec50():
    assert hill(50.0, bottom=0.0, top=100.0, ec50=50.0, slope=1.0) == pytest.approx(50.0)
    assert hill(1e-6, 0.0, 100.0, 50.0, 1.0) == pytest.approx(0.0, abs=0.1)
    assert hill(1e6, 0.0, 100.0, 50.0, 1.0) == pytest.approx(100.0, abs=0.1)


def test_ec50_is_recovered_from_synthetic_data():
    doses = np.array([0.0, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0])
    rng = np.random.default_rng(1)
    responses = hill(doses, bottom=60.0, top=20.0, ec50=30.0, slope=1.2) + rng.normal(0, 0.5, doses.size)
    fit = fit_dose_response(doses, responses)
    assert isinstance(fit, DoseResponseFit)
    assert fit.ec50 == pytest.approx(30.0, rel=0.15)
    assert fit.r_squared > 0.95
    assert fit.ec50_ci[0] < fit.ec50 < fit.ec50_ci[1]


def test_fit_gives_a_smooth_curve_for_plotting():
    doses = np.array([0.0, 1.0, 3.0, 10.0, 30.0, 100.0])
    responses = hill(doses, 60.0, 20.0, 10.0, 1.0)
    fit = fit_dose_response(doses, responses)
    assert len(fit.curve_doses) >= 50
    assert fit.curve_doses[0] > 0                                  # log eksende çizilir
    assert fit.curve_response.shape == fit.curve_doses.shape


def test_fit_needs_at_least_four_doses():
    with pytest.raises(ValueError, match="en az 4"):
        fit_dose_response(np.array([0.0, 1.0, 10.0]), np.array([60.0, 50.0, 30.0]))


def test_fit_returns_none_ec50_when_there_is_no_response():
    # Doz arttıkça yanıt değişmiyorsa EC50 anlamsızdır; hata vermek yerine None döner.
    doses = np.array([0.0, 1.0, 3.0, 10.0, 30.0, 100.0])
    rng = np.random.default_rng(2)
    fit = fit_dose_response(doses, 60.0 + rng.normal(0, 0.5, doses.size))
    assert fit.ec50 is None
    assert any(w.code == "no_dose_response" for w in fit.warnings)


def test_group_comparison_adds_the_dose_response_fit():
    rng = np.random.default_rng(3)
    groups = {}
    for dose in (0.0, 1.0, 3.0, 10.0, 30.0, 100.0):
        mean = hill(dose, 60.0, 20.0, 10.0, 1.2)
        name = "kontrol" if dose == 0 else f"kafein {dose:g}"
        groups[(name, None if dose == 0 else dose)] = list(mean + rng.normal(0, 1.0, 4))
    result = group_comparison(_measurements(groups))
    assert result.ec50 == pytest.approx(10.0, rel=0.3)
    assert result.curve_doses is not None and result.curve_response is not None
