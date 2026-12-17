# Grup karşılaştırmaları.
# Her doz grubunun kontrole göre yüzde değişimini hesaplar (BPM ve yüzme metrikleri için).
# Gruplar arası fark testi yapar (ANOVA veya Kruskal-Wallis) ve her doz grubunu kontrolle karşılaştırır.
# Aynı seride sıcaklık, yaş, kare hızı veya süre farklı videolar varsa uyarı verir.
# Sorumlu: Vahit

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy import stats

from daphniavision.analysis.dose_response import MIN_DOSES, fit_dose_response
from daphniavision.schemas import AnalysisWarning, GroupComparison, GroupSummary, Severity

MIN_N_FOR_ANOVA = 5          # her grupta bu kadar ölçüm yoksa sıra (rank) testi kullanılır
NORMALITY_ALPHA = 0.05       # Shapiro-Wilk bu değerin altında kalırsa dağılım normal sayılmaz
CONTROL_LABEL = "kontrol"

# Koşul farkı uyarıları: aynı seride bu alanlar videodan videoya değişmemeli.
CONDITION_FIELDS = (
    ("temperature_c", "temperature_differs", "Sıcaklık", "°C", 0.5),
    ("age_days", "age_differs", "Yaş", "gün", 0.5),
    ("wait_time_min", "wait_time_differs", "Bekleme süresi", "dk", 1.0),
    ("fps", "fps_differs", "Kare hızı", "FPS", 0.5),
    ("duration_s", "duration_differs", "Kayıt süresi", "sn", 5.0),
)


@dataclass(frozen=True)
class Measurement:
    """Karşılaştırmaya giren tek bir ölçüm (kalpte bir video, yüzmede bir kuyucuk)."""

    subject: str             # video adı veya kuyucuk etiketi
    group: str               # grup adı (ör. "kontrol", "kafein 25 mg/L")
    dose: float | None
    is_control: bool
    value: float


def percent_change(value: float, control_mean: float | None) -> float | None:
    """Kontrole göre yüzde değişim. Kontrol yoksa veya sıfırsa None."""
    if control_mean is None or control_mean == 0 or not np.isfinite(control_mean):
        return None
    return (value - control_mean) / control_mean * 100.0


def measurements_from_history(
    rows: Sequence[dict[str, Any]],
    metric: str = "bpm",
    min_reliability: float | None = None,
) -> list[Measurement]:
    """db.list_history() satırlarını Measurement listesine çevirir (kalp analizleri).

    Sonucu olmayan (metrik None) analizler atlanır. min_reliability verilirse güvenilirliği
    bunun altında kalan sonuçlar da atlanır (ör. ışık titremesi yüzünden hatalı ölçümler).
    """
    measurements: list[Measurement] = []
    for row in rows:
        value = row.get(metric)
        if value is None:
            continue
        reliability = row.get("reliability")
        if min_reliability is not None and (reliability is None or reliability < min_reliability):
            continue
        is_control = bool(row.get("is_control"))
        measurements.append(Measurement(
            subject=str(row.get("original_name") or row.get("run_id") or ""),
            group=_group_name(row, is_control),
            dose=None if is_control else _float(row.get("dose")),
            is_control=is_control,
            value=float(value),
        ))
    return measurements


def _group_name(row: dict[str, Any], is_control: bool) -> str:
    """Grup adı: kontrol grubu "kontrol", diğerleri "madde doz birim"."""
    if is_control:
        return CONTROL_LABEL
    substance = (row.get("substance") or "").strip() or "madde"
    dose = _float(row.get("dose"))
    if dose is None:
        return substance
    unit = (row.get("dose_unit") or "mg/L").strip()
    return f"{substance} {dose:g} {unit}".strip()


def _float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def compare_groups(values: Sequence[Sequence[float]]) -> tuple[str, float | None]:
    """Birden çok grubun aynı olup olmadığını sınar.

    Her grupta en az MIN_N_FOR_ANOVA ölçüm varsa ve dağılımlar normale uygunsa tek yönlü ANOVA,
    değilse Kruskal-Wallis (iki grupta Mann-Whitney U) kullanılır.
    Döndürür: (test adı, p değeri). İki gruptan az varsa (test adı, None).
    """
    groups = [np.asarray(v, dtype=float) for v in values if len(v) > 0]
    if len(groups) < 2:
        return "", None
    small = any(len(g) < MIN_N_FOR_ANOVA for g in groups)
    normal = not small and all(_looks_normal(g) for g in groups)
    if normal:
        if len(groups) == 2:
            stat, p = stats.ttest_ind(groups[0], groups[1], equal_var=False)
            return "Welch t-testi", float(p)
        stat, p = stats.f_oneway(*groups)
        return "Tek yönlü ANOVA", float(p)
    if len(groups) == 2:
        stat, p = stats.mannwhitneyu(groups[0], groups[1], alternative="two-sided")
        return "Mann-Whitney U", float(p)
    stat, p = stats.kruskal(*groups)
    return "Kruskal-Wallis", float(p)


def _looks_normal(values: np.ndarray) -> bool:
    """Shapiro-Wilk ile kaba normallik kontrolü (3'ten az ölçümde karar verilemez)."""
    if len(values) < 3 or np.allclose(values, values[0]):
        return False
    try:
        return float(stats.shapiro(values).pvalue) >= NORMALITY_ALPHA
    except ValueError:
        return False


def group_comparison(
    measurements: Sequence[Measurement],
    metric: str = "bpm",
    unit_of_observation: str = "video",
) -> GroupComparison:
    """Grupları özetler, aralarındaki farkı sınar ve mümkünse doz-yanıt eğrisini oturtur.

    Gruplar kontrol önce, sonra doza göre artan şekilde sıralanır. Her doz grubu ayrıca kontrolle
    tek tek karşılaştırılır (GroupSummary.p_vs_control).
    """
    warnings: list[AnalysisWarning] = []
    by_group: dict[str, list[Measurement]] = {}
    for item in measurements:
        by_group.setdefault(item.group, []).append(item)
    if not by_group:
        return GroupComparison(metric=metric, unit_of_observation=unit_of_observation, groups=[],
                               warnings=[AnalysisWarning("no_data", "Karşılaştırılacak ölçüm yok.",
                                                         Severity.WARNING)])

    control_values = [m.value for items in by_group.values() for m in items if m.is_control]
    control_mean = float(np.mean(control_values)) if control_values else None
    if control_mean is None:
        warnings.append(AnalysisWarning(
            "no_control",
            "Kontrol grubu yok; yüzde değişim hesaplanamadı. Karşılaştırma için kontrol videoları gerekir.",
            Severity.WARNING,
        ))

    summaries: list[GroupSummary] = []
    for name, items in by_group.items():
        values = np.array([m.value for m in items], dtype=float)
        is_control = items[0].is_control
        summaries.append(GroupSummary(
            group=name,
            dose=items[0].dose,
            is_control=is_control,
            n=len(values),
            mean=float(values.mean()),
            sd=float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            pct_change_vs_control=None if is_control else percent_change(float(values.mean()), control_mean),
            p_vs_control=None,
        ))
    summaries.sort(key=lambda g: (not g.is_control, g.dose if g.dose is not None else 0.0, g.group))

    # Her doz grubunu kontrolle tek tek karşılaştır.
    if control_values:
        for summary in summaries:
            if summary.is_control:
                continue
            values = [m.value for m in by_group[summary.group]]
            summary.p_vs_control = compare_groups([control_values, values])[1]

    test_name, p_value = compare_groups([[m.value for m in by_group[s.group]] for s in summaries])
    if len(summaries) < 2:
        warnings.append(AnalysisWarning(
            "single_group",
            "Tek grup var; karşılaştırma yapılamadı. En az bir kontrol ve bir doz grubu gerekir.",
            Severity.INFO,
        ))

    result = GroupComparison(
        metric=metric,
        unit_of_observation=unit_of_observation,
        groups=summaries,
        test_name=test_name,
        p_value=p_value,
        warnings=warnings,
    )

    # Doz-yanıt: kontrol 0 doz sayılır; en az MIN_DOSES farklı doz gerekir.
    doses = [0.0 if s.is_control else s.dose for s in summaries]
    if all(d is not None for d in doses) and len(set(doses)) >= MIN_DOSES:
        fit = fit_dose_response(np.array(doses, dtype=float),
                                np.array([s.mean for s in summaries], dtype=float))
        result.ec50 = fit.ec50
        result.ec50_ci = fit.ec50_ci
        result.curve_doses = fit.curve_doses
        result.curve_response = fit.curve_response
        result.warnings.extend(fit.warnings)
    return result


def condition_warnings(rows: Sequence[dict[str, Any]]) -> list[AnalysisWarning]:
    """Aynı seride koşulları farklı videolar varsa uyarır (sıcaklık, yaş, bekleme, FPS, süre).

    Fark ölçümü etkileyebilir: sıcaklık arttıkça kalp hızlanır. Analizi durdurmaz, bilgi verir.
    """
    warnings: list[AnalysisWarning] = []
    for field_name, code, label, unit, tolerance in CONDITION_FIELDS:
        values = [(_float(row.get(field_name)), row.get("original_name") or "") for row in rows]
        numbers = [v for v, _ in values if v is not None]
        if len(numbers) < 2 or max(numbers) - min(numbers) <= tolerance:
            continue
        warnings.append(AnalysisWarning(
            code,
            f"{label} videodan videoya değişiyor: {min(numbers):g}-{max(numbers):g} {unit}. "
            "Karşılaştırmayı etkileyebilir.",
            Severity.WARNING,
        ))
    return warnings
