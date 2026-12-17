# Doz-yanıt eğrisi ve EC50.
# 4 parametreli lojistik (Hill) modelini doz-yanıt verisine (BPM, yüzme hızı veya hareketsiz oranı)
# oturtur ve EC50 değerini hesaplar.
# Sorumlu: Vahit

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import curve_fit

from daphniavision.schemas import AnalysisWarning, Severity

MIN_DOSES = 4                 # eğri oturtmak için en az bu kadar farklı doz gerekir
CURVE_POINTS = 200            # çizim için eğri üstünde kaç nokta hesaplanır
MIN_EFFECT_FRACTION = 0.05    # yanıt, kontrol düzeyinin en az bu oranı kadar değişmeli (yoksa EC50 yok)
ZERO_DOSE_FACTOR = 10.0       # log eksende 0 dozun yerine en küçük dozun bu kadar altı kullanılır


@dataclass(frozen=True)
class DoseResponseFit:
    """Doz-yanıt eğrisinin sonucu."""

    ec50: float | None
    ec50_ci: tuple[float, float] | None
    bottom: float             # en düşük dozdaki (kontrol) yanıt düzeyi
    top: float                # en yüksek dozdaki yanıt düzeyi
    slope: float              # Hill eğimi
    r_squared: float
    curve_doses: np.ndarray   # çizim için doz ekseni (log aralıklı)
    curve_response: np.ndarray
    warnings: list[AnalysisWarning] = field(default_factory=list)


def hill(dose, bottom: float, top: float, ec50: float, slope: float):
    """4 parametreli lojistik (Hill) modeli.

    dose = EC50'de yanıt, bottom ile top'un tam ortasındadır. dose 0'a giderken bottom'a,
    sonsuza giderken top'a yaklaşır. slope eğrinin dikliğidir.
    """
    dose = np.asarray(dose, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.power(np.maximum(dose, 1e-12) / ec50, slope)
    return bottom + (top - bottom) * ratio / (1.0 + ratio)


def fit_dose_response(doses, responses) -> DoseResponseFit:
    """Doz-yanıt verisine Hill eğrisi oturtur ve EC50'yi hesaplar.

    doses/responses: her doz için bir ortalama yanıt (ya da tek tek ölçümler).
    Hata: 4'ten az farklı doz varsa ValueError.
    Doz arttıkça yanıt değişmiyorsa ec50 None döner ve 'no_dose_response' uyarısı eklenir.
    """
    x = np.asarray(doses, dtype=float)
    y = np.asarray(responses, dtype=float)
    if x.shape != y.shape:
        raise ValueError("doz ve yanıt dizileri aynı uzunlukta olmalı")
    unique = np.unique(x)
    if unique.size < MIN_DOSES:
        raise ValueError(f"Doz-yanıt eğrisi için en az {MIN_DOSES} farklı doz gerekir "
                         f"(verilen: {unique.size}).")

    order = np.argsort(x)
    x_sorted, y_sorted = x[order], y[order]
    bottom0 = float(y_sorted[:max(1, len(y) // 4)].mean())
    top0 = float(y_sorted[-max(1, len(y) // 4):].mean())
    positive = unique[unique > 0]
    ec50_0 = float(np.exp(np.log(positive).mean())) if positive.size else 1.0

    warnings: list[AnalysisWarning] = []
    span = abs(top0 - bottom0)
    if span < MIN_EFFECT_FRACTION * max(abs(bottom0), 1e-9):
        warnings.append(AnalysisWarning(
            "no_dose_response",
            "Doz arttıkça yanıt belirgin biçimde değişmiyor; EC50 hesaplanamaz.",
            Severity.INFO,
        ))
        return DoseResponseFit(None, None, bottom0, top0, 1.0, 0.0,
                               *_curve(unique, bottom0, top0, ec50_0, 1.0), warnings=warnings)

    try:
        params, covariance = curve_fit(
            hill, x, y, p0=[bottom0, top0, ec50_0, 1.0], maxfev=20000,
            bounds=([-np.inf, -np.inf, 1e-9, 0.1], [np.inf, np.inf, np.inf, 10.0]),
        )
    except (RuntimeError, ValueError) as exc:
        warnings.append(AnalysisWarning(
            "dose_response_fit_failed", f"Doz-yanıt eğrisi oturtulamadı: {exc}", Severity.WARNING))
        return DoseResponseFit(None, None, bottom0, top0, 1.0, 0.0,
                               *_curve(unique, bottom0, top0, ec50_0, 1.0), warnings=warnings)

    bottom, top, ec50, slope = (float(p) for p in params)
    fitted = hill(x, bottom, top, ec50, slope)
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    ci = None
    if covariance is not None and np.all(np.isfinite(covariance)):
        se = float(np.sqrt(np.abs(covariance[2, 2])))
        if np.isfinite(se) and se > 0:
            ci = (max(0.0, ec50 - 1.96 * se), ec50 + 1.96 * se)
    if not (unique.min() <= ec50 <= unique.max() * 10):
        warnings.append(AnalysisWarning(
            "ec50_out_of_range",
            f"EC50 ({ec50:.3g}) denenen doz aralığının dışında; daha geniş doz aralığı gerekir.",
            Severity.WARNING,
        ))
    return DoseResponseFit(ec50, ci, bottom, top, slope, r_squared,
                           *_curve(unique, bottom, top, ec50, slope), warnings=warnings)


def _curve(doses: np.ndarray, bottom: float, top: float, ec50: float, slope: float):
    """Çizim için log aralıklı doz ekseni ve üstündeki yanıt değerleri.

    0 doz log eksende gösterilemez; onun yerine en küçük pozitif dozun ZERO_DOSE_FACTOR katı altı
    başlangıç alınır.
    """
    positive = doses[doses > 0]
    low = (positive.min() / ZERO_DOSE_FACTOR) if positive.size else 0.1
    high = (positive.max() * 2.0) if positive.size else 10.0
    axis = np.logspace(np.log10(low), np.log10(high), CURVE_POINTS)
    return axis, hill(axis, bottom, top, ec50, slope)
