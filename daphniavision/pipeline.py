"""Tüm analiz adımlarını sırayla çalıştıran ana akış.

Analiz türüne göre iki kol vardır:
  Kalp:  video -> ön işleme -> kalp tespiti -> sinyal çıkarma -> filtre -> BPM ve ritim -> sonuç.
  Yüzme: video -> ön işleme -> kuyucuk tespiti -> kenar maskeleme -> canlı tespiti -> takip
         -> piksel/mm ölçeği -> hız, mesafe, donma süresi -> sonuç.
Site, toplu analiz betiği ve testler yalnızca buradaki run() fonksiyonunu çağırır.
Sitedeki ilerleme çubuğu için ilerleme bilgisi de buradan gönderilir.

Modüller arası giriş fonksiyonları (sözleşme):
  daphniavision.preprocessing.preprocess(video_path, meta, progress, *, work_dir) -> PreprocessedVideo   [Ali]
  daphniavision.swimming.analyze(video, meta, overrides, progress)               -> LineOutput          [Vahit]
  daphniavision.heart.analyze(video, meta, overrides, progress)                  -> LineOutput          [Mustafa]
Bu fonksiyonlar henüz yazılmamışsa run() açıklayıcı bir StageNotReadyError verir; run kaydı 'hata' olarak işaretlenir.

Run klasörü (data/processed/runs/<run_id>/):
  artifacts.npz    : hattın dizileri (HEART_ARTIFACT_KEYS...) + ön işleme dizileri (PREPROCESS_ARTIFACT_KEYS)
  preprocess.json  : video bilgisi, kullanılan ön işleme ayarları, kalite özeti (tekrarlanabilirlik)
  work/            : geçici np.memmap kare dosyaları; run bitince silinir

İlerleme oranları: ön işleme %0-30, hat analizi %30-90, kaydetme %90-100.

Sorumlu: Ali
"""

from __future__ import annotations

import importlib
import inspect
import json
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from daphniavision import config
from daphniavision.schemas import (
    AnalysisResult,
    AnalysisType,
    ExperimentMeta,
    LineOutput,
    Overrides,
    PreprocessedVideo,
    ProgressCallback,
    RunStatus,
)

# (modül, fonksiyon) çiftleri. Hat sahipleri giriş fonksiyonlarını bu adlarla yazar.
PREPROCESS_ENTRYPOINT: tuple[str, str] = ("daphniavision.preprocessing", "preprocess")
LINE_ENTRYPOINTS: dict[AnalysisType, tuple[str, str]] = {
    AnalysisType.SWIMMING: ("daphniavision.swimming", "analyze"),
    AnalysisType.HEART: ("daphniavision.heart", "analyze"),
}

_PREPROCESS_SPAN = (0.0, 0.3)
_LINE_SPAN = (0.3, 0.9)
_SAVE_SPAN = (0.9, 1.0)


class PipelineError(RuntimeError):
    """Analiz sırasında oluşan hata. run_id, hatanın hangi kayda yazıldığını gösterir."""

    def __init__(self, message: str, run_id: str | None = None) -> None:
        super().__init__(message)
        self.run_id = run_id


class StageNotReadyError(PipelineError):
    """Çağrılan modülün giriş fonksiyonu henüz yazılmamış."""


def runs_dir() -> Path:
    """Run artefaktlarının yazılacağı kök klasör."""
    return Path(config.RUNS_DIR)


def _resolve(entry: tuple[str, str], stage_name: str) -> Callable[..., Any]:
    module_name, func_name = entry
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise StageNotReadyError(f"{stage_name}: '{module_name}' modülü yüklenemedi ({exc}).") from exc
    func = getattr(module, func_name, None)
    if not callable(func):
        raise StageNotReadyError(
            f"{stage_name} henüz hazır değil: '{module_name}.{func_name}()' fonksiyonu tanımlı değil."
        )
    return func


def _accepts_kwarg(func: Callable[..., Any], name: str) -> bool:
    """func bu adlı anahtar kelime argümanını (veya **kwargs) kabul ediyor mu?

    Eski sözleşmeyle yazılmış ön işleme yerine geçenler (testlerdeki geçici fonksiyonlar)
    yalnızca (video_path, meta, progress) alır; onlara work_dir gönderilmez.
    """
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _sub_progress(progress: ProgressCallback | None, span: tuple[float, float]) -> ProgressCallback:
    """Alt adımın 0-1 ilerlemesini genel ilerlemedeki aralığa (span) dönüştürür."""
    start, end = span

    def report(fraction: float, stage: str) -> None:
        if progress is not None:
            progress(start + (end - start) * float(min(max(fraction, 0.0), 1.0)), stage)

    return report


def _save_run_files(
    run_dir: Path, video: PreprocessedVideo, output: LineOutput, overrides: Overrides | None,
) -> str:
    """Hattın ve ön işlemenin dizilerini artifacts.npz'ye, ön işleme özetini preprocess.json'a yazar."""
    run_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {k: np.asarray(v) for k, v in output.artifacts.items()}
    arrays["pre_timestamps"] = np.asarray(video.timestamps)
    if video.motion is not None:
        arrays["pre_motion"] = np.asarray(video.motion)
    if video.quality is not None:
        arrays["pre_bad_frames"] = np.asarray(video.quality.bad_frames)
    if overrides is not None and overrides.roi_mask is not None:
        arrays["override_roi_mask"] = np.asarray(overrides.roi_mask)
    np.savez_compressed(run_dir / "artifacts.npz", **arrays)

    summary = {
        "source_path": video.source_path,
        "read_path": video.read_path,
        "info": video.info.to_dict() if video.info else None,
        "fps": video.fps,
        "n_frames": int(len(video.timestamps)),
        "frame_size": list(video.frame_size),
        "original_size": list(video.original_size),
        "scale": video.scale,
        "crop": list(video.crop) if video.crop else None,
        "is_vfr": video.is_vfr,
        "settings": video.settings,
        "quality": {
            "good_ratio": video.quality.good_ratio,
            "blurry": int(video.quality.blurry.sum()),
            "too_dark": int(video.quality.too_dark.sum()),
            "too_bright": int(video.quality.too_bright.sum()),
            "out_of_frame": int(video.quality.out_of_frame.sum()),
        } if video.quality else None,
    }
    (run_dir / "preprocess.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(run_dir)


def _release(video: PreprocessedVideo | None) -> None:
    """Ön işlemenin geçici kare dosyalarını siler (hata olsa bile analizi bozmaz)."""
    if video is None or not video.temp_files:
        return
    try:
        from daphniavision.preprocessing import release

        release(video)
    except Exception:  # silinemeyenleri cleanup_stale_work() sonra temizler
        pass


def load_artifacts(result: AnalysisResult) -> dict[str, np.ndarray]:
    """Bir sonucun dizi artefaktlarını yükler (sonuç sayfaları ve rapor için). Yoksa boş sözlük."""
    if not result.artifacts_dir:
        return {}
    path = Path(result.artifacts_dir) / "artifacts.npz"
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def load_preprocess_summary(result: AnalysisResult) -> dict[str, Any]:
    """Bir sonucun preprocess.json özetini yükler (video bilgisi, ayarlar, kalite özeti). Yoksa boş sözlük."""
    if not result.artifacts_dir:
        return {}
    path = Path(result.artifacts_dir) / "preprocess.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def run(
    video_path: str | Path,
    meta: ExperimentMeta,
    *,
    overrides: Overrides | None = None,
    progress: ProgressCallback | None = None,
    store: bool = True,
    original_name: str = "",
    video_id: int | None = None,
    db_path: str | Path | None = None,
) -> AnalysisResult:
    """Bir videoyu analiz eder ve AnalysisResult döndürür.

    video_path    : diskteki video dosyası.
    meta          : deney bilgileri; meta.analysis_type hangi hattın çalışacağını belirler.
    overrides     : elle düzeltmeler (yeniden analiz için).
    progress      : progress(oran 0-1, aşama adı) şeklinde çağrılan geri bildirim fonksiyonu.
    store         : True ise video, run kaydı ve sonuç veritabanına yazılır (site ve toplu analiz).
                    False ise veritabanına yazılmaz (testler); run klasörü yine oluşturulur.
    video_id      : yeniden analizde mevcut video kaydı; verilmezse yeni video kaydı açılır.

    Hata olursa run kaydı 'hata' olarak işaretlenir ve PipelineError (run_id ile) fırlatılır.
    """
    from daphniavision.storage import db  # döngüsel import olmaması için burada

    video_path = Path(video_path)
    problems = meta.validate()
    if problems:
        raise PipelineError("Deney bilgileri geçersiz: " + " ".join(problems))
    if not video_path.exists():
        raise PipelineError(f"Video dosyası bulunamadı: {video_path}")

    try:  # önceki yarım kalmış run'ların geçici dosyaları
        from daphniavision.preprocessing import cleanup_stale_work

        cleanup_stale_work()
    except Exception:
        pass

    if store:
        db.init_db(db_path)
        if video_id is None:
            video_id = db.add_video(meta, video_path, original_name or video_path.name, db_path=db_path)
        run_id = db.create_run(video_id, overrides, db_path=db_path)
        db.update_run(run_id, status=RunStatus.RUNNING, stage="basladi", progress=0.0, db_path=db_path)
    else:
        run_id = uuid.uuid4().hex
    run_dir = runs_dir() / run_id

    last_stage: list[str] = [""]

    def report(fraction: float, stage: str) -> None:
        if progress is not None:
            progress(fraction, stage)
        # Veritabanına yalnızca aşama değişince yazılır (her karede yazmamak için).
        if store and stage != last_stage[0]:
            last_stage[0] = stage
            db.update_run(run_id, stage=stage, progress=fraction, db_path=db_path)

    t0 = time.perf_counter()
    video: PreprocessedVideo | None = None
    try:
        report(0.0, "on_isleme")
        preprocess = _resolve(PREPROCESS_ENTRYPOINT, "Ön işleme")
        pre_kwargs = {"work_dir": run_dir / "work"} if _accepts_kwarg(preprocess, "work_dir") else {}
        video = preprocess(video_path, meta, _sub_progress(report, _PREPROCESS_SPAN), **pre_kwargs)
        if not isinstance(video, PreprocessedVideo):
            raise PipelineError("Ön işleme PreprocessedVideo döndürmedi.")
        if store and video.info is not None:
            db.update_video_info(video_id, video.info, db_path=db_path)

        report(_LINE_SPAN[0], f"analiz_{meta.analysis_type.value}")
        analyze = _resolve(LINE_ENTRYPOINTS[meta.analysis_type], f"{meta.analysis_type.value} analizi")
        output: LineOutput = analyze(video, meta, overrides, _sub_progress(report, _LINE_SPAN))
        if not isinstance(output, LineOutput):
            raise PipelineError(f"{meta.analysis_type.value} analizi LineOutput döndürmedi.")

        report(_SAVE_SPAN[0], "kaydetme")
        artifacts_dir = _save_run_files(run_dir, video, output, overrides)
        warnings = list(video.quality.warnings if video.quality else []) + list(output.warnings)
        output.artifacts.clear()  # kare görünümlerini (memmap) bırak; dosyalar silinebilsin

        result = AnalysisResult(
            run_id=run_id,
            analysis_type=meta.analysis_type,
            meta=meta,
            status=RunStatus.DONE,
            video_id=video_id,
            heart=output.heart,
            wells=list(output.wells),
            warnings=warnings,
            artifacts_dir=artifacts_dir,
            processing_time_s=time.perf_counter() - t0,
        )
        if store:
            db.save_result(result, db_path=db_path)
        if progress is not None:
            progress(1.0, "tamamlandi")
        return result

    except Exception as exc:
        message = str(exc) or exc.__class__.__name__
        if store:
            db.update_run(run_id, status=RunStatus.FAILED, error=message, db_path=db_path)
        if isinstance(exc, PipelineError):
            exc.run_id = run_id
            raise
        raise PipelineError(f"Analiz başarısız: {message}", run_id=run_id) from exc
    finally:
        _release(video)
