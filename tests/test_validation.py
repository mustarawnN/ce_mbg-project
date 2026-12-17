# Doğrulama testleri (daphniavision/analysis/validation.py).
# T10 / REQ-04: yazılımın ölçtüğü kalp hızı, MBG ekibinin videoyu yavaşlatıp ELLE saydığı değerlerle
# karşılaştırılır. Hedef: Pearson r >= 0,90 ve ortalama mutlak hata <= 10 BPM.
#
# Elle sayım CSV'si (çekim rehberindeki biçim):
#   video_id, sayan_kisi, baslangic_s, bitis_s, atim_sayisi, not
# Aynı video iki kişi tarafından sayıldıysa iki satır olur; ikisinin ortalaması alınır ve iki kişinin
# birbiriyle ne kadar uyuştuğu da raporlanır (elle saymanın kendi hata payı).
# Sorumlu: Vahit

from pathlib import Path

import numpy as np
import pytest

from daphniavision.analysis.validation import (
    ManualCount,
    agreement,
    compare,
    bpm_in_window,
    counter_agreement,
    meets_requirement,
    read_manual_counts,
    report_lines,
    software_bpm_for,
)

CSV = (
    "video_id,sayan_kisi,baslangic_s,bitis_s,atim_sayisi,not\n"
    "kafein_d1_c01,Ayşe,0,20,21,\n"
    "kafein_d1_c01,Mehmet,0,20,22,son 3 sn bulanık\n"
    "etanol_d2_c03,Ayşe,5,25,15,\n"
)


# ---------------------------------------------------------------------------
# Elle sayım dosyasının okunması
# ---------------------------------------------------------------------------

def test_reads_the_counting_csv(tmp_path):
    path = tmp_path / "elle_sayim.csv"
    path.write_text(CSV, encoding="utf-8")
    rows = read_manual_counts(path)
    assert len(rows) == 3
    first = rows[0]
    assert isinstance(first, ManualCount)
    assert (first.video_id, first.counter, first.beats) == ("kafein_d1_c01", "Ayşe", 21)
    assert first.bpm == pytest.approx(63.0)          # 21 atım / 20 sn
    assert rows[1].note == "son 3 sn bulanık"


def test_csv_with_turkish_characters_and_bom_is_read(tmp_path):
    # Excel'den kaydedilen CSV başına BOM koyar ve noktalı virgül kullanabilir.
    path = tmp_path / "excel.csv"
    path.write_text("﻿video_id;sayan_kisi;baslangic_s;bitis_s;atim_sayisi;not\n"
                    "kontrol_1;Ayşe;0;20;21;\n", encoding="utf-8")
    rows = read_manual_counts(path)
    assert len(rows) == 1 and rows[0].video_id == "kontrol_1" and rows[0].counter == "Ayşe"


def test_missing_column_is_explained(tmp_path):
    path = tmp_path / "eksik.csv"
    path.write_text("video_id,atim_sayisi\nkontrol_1,21\n", encoding="utf-8")
    with pytest.raises(ValueError, match="baslangic_s"):
        read_manual_counts(path)


def test_zero_length_window_is_rejected(tmp_path):
    path = tmp_path / "sifir.csv"
    path.write_text("video_id,sayan_kisi,baslangic_s,bitis_s,atim_sayisi,not\nk1,Ayşe,5,5,10,\n",
                    encoding="utf-8")
    with pytest.raises(ValueError, match="süre"):
        read_manual_counts(path)


# ---------------------------------------------------------------------------
# Yazılımın aynı zaman aralığındaki sonucu
# ---------------------------------------------------------------------------

def test_software_bpm_is_measured_in_the_same_window():
    # Sayan kişi 10-20. saniyeye baktıysa yazılımın da o aralığa bakması gerekir.
    beats = np.arange(0.0, 30.0, 1.0)            # saniyede bir atım = 60 BPM
    assert bpm_in_window(beats, 10.0, 20.0) == pytest.approx(60.0, abs=1.0)


def test_window_without_beats_has_no_bpm():
    assert bpm_in_window(np.array([1.0, 2.0]), 10.0, 20.0) is None


def test_software_bpm_falls_back_to_the_whole_video():
    # Atım zamanları kayıtlı değilse (eski analiz) videonun tamamının BPM'i kullanılır.
    row = ManualCount("k1", "Ayşe", 0.0, 20.0, 21, "")
    assert software_bpm_for(row, beat_times=None, whole_video_bpm=62.0) == 62.0
    assert software_bpm_for(row, beat_times=np.arange(0, 20, 1.0), whole_video_bpm=62.0) == pytest.approx(60, abs=1)


# ---------------------------------------------------------------------------
# Uyum istatistikleri (Pearson r, MAE, Bland-Altman)
# ---------------------------------------------------------------------------

def test_agreement_of_identical_measurements_is_perfect():
    values = [60.0, 70.0, 80.0, 90.0]
    result = agreement(values, values)
    assert result.n == 4
    assert result.pearson_r == pytest.approx(1.0)
    assert result.mae == pytest.approx(0.0)
    assert result.bias == pytest.approx(0.0)
    assert result.within_tolerance == pytest.approx(1.0)


def test_agreement_reports_error_bias_and_limits():
    manual = [60.0, 70.0, 80.0, 90.0]
    software = [62.0, 72.0, 82.0, 92.0]          # her ölçümde 2 BPM yüksek
    result = agreement(manual, software)
    assert result.mae == pytest.approx(2.0)
    assert result.bias == pytest.approx(2.0)     # yazılım - elle
    assert result.sd == pytest.approx(0.0, abs=1e-9)
    assert (result.loa_low, result.loa_high) == pytest.approx((2.0, 2.0))
    assert result.pearson_r == pytest.approx(1.0)


def test_agreement_counts_how_many_are_within_the_tolerance():
    result = agreement([60.0, 60.0, 60.0, 60.0], [62.0, 65.0, 71.0, 80.0], tolerance_bpm=10.0)
    assert result.within_tolerance == pytest.approx(0.5)     # 4 ölçümün 2'si 10 BPM içinde


def test_agreement_needs_at_least_two_pairs():
    assert agreement([60.0], [62.0]).pearson_r is None       # tek ölçümle korelasyon hesaplanmaz
    with pytest.raises(ValueError, match="eşit"):
        agreement([60.0, 70.0], [62.0])


# ---------------------------------------------------------------------------
# Gereksinim kontrolü (REQ-04) ve sayan kişilerin birbiriyle uyumu
# ---------------------------------------------------------------------------

def test_requirement_passes_when_correlation_is_high_and_error_small():
    ok, message = meets_requirement(agreement([60.0, 70.0, 80.0], [61.0, 69.0, 82.0]))
    assert ok and "geçti" in message.lower()


@pytest.mark.parametrize("software", [
    [100.0, 65.0, 80.0],        # korelasyon düşük
    [80.0, 90.0, 100.0],        # korelasyon yüksek ama hata 20 BPM
])
def test_requirement_fails_and_says_why(software):
    ok, message = meets_requirement(agreement([60.0, 70.0, 80.0], software))
    assert not ok and ("r" in message or "hata" in message.lower())


def test_counters_are_compared_with_each_other():
    rows = [
        ManualCount("v1", "Ayşe", 0, 20, 21, ""),
        ManualCount("v1", "Mehmet", 0, 20, 22, ""),
        ManualCount("v2", "Ayşe", 0, 20, 30, ""),
        ManualCount("v2", "Mehmet", 0, 20, 30, ""),
        ManualCount("v3", "Ayşe", 0, 20, 25, ""),      # tek sayım: karşılaştırmaya girmez
    ]
    result = counter_agreement(rows)
    assert result.n == 2
    assert result.mae == pytest.approx(1.5)            # 3 BPM ve 0 BPM farkın ortalaması


def test_counter_agreement_without_pairs_is_empty():
    assert counter_agreement([ManualCount("v1", "Ayşe", 0, 20, 21, "")]) is None


# ---------------------------------------------------------------------------
# Hepsini birleştiren karşılaştırma ve rapor
# ---------------------------------------------------------------------------

def _rows():
    return [
        ManualCount("v1", "Ayşe", 0, 20, 21, ""),      # 63 BPM
        ManualCount("v1", "Mehmet", 0, 20, 20, ""),    # 60 BPM
        ManualCount("v2", "Ayşe", 0, 20, 30, ""),      # 90 BPM
        ManualCount("v3", "Ayşe", 0, 20, 25, ""),      # 75 BPM; yazılımda sonucu yok
    ]


def test_comparison_averages_the_counters_and_pairs_with_the_software():
    software = {"v1": (62.0, None), "v2": (88.0, None)}
    result = compare(_rows(), software)
    assert [p.video_id for p in result.pairs] == ["v1", "v2"]
    assert result.pairs[0].manual_bpm == pytest.approx(61.5)    # 63 ve 60'ın ortalaması
    assert result.pairs[0].counters == 2
    assert result.pairs[0].software_bpm == 62.0
    assert result.agreement.n == 2
    assert result.missing == ["v3"]                             # yazılım sonucu bulunamayan video


def test_comparison_uses_the_counted_window_when_beat_times_exist():
    software = {"v1": (120.0, np.arange(0.0, 20.0, 1.0))}       # tüm video 120 BPM ama 0-20 sn'de 60
    result = compare([ManualCount("v1", "Ayşe", 0, 20, 20, "")], software)
    assert result.pairs[0].software_bpm == pytest.approx(60.0, abs=1.0)


def test_comparison_without_any_pair_is_reported_not_crashed():
    result = compare(_rows(), {})
    assert result.pairs == [] and result.agreement is None
    assert len(result.missing) == 3
    assert any("eşleşen" in line.lower() for line in report_lines(result))


def test_report_text_lists_the_numbers_and_the_verdict():
    software = {"v1": (62.0, None), "v2": (88.0, None)}
    text = "\n".join(report_lines(compare(_rows(), software)))
    assert "REQ-04" in text
    assert "Pearson" in text and "Bland" in text
    assert "v3" in text                                          # eksik video rapora yazılır
    assert "Ortalama mutlak hata" in text


# ---------------------------------------------------------------------------
# Komut satırı betiği (scripts/validate.py)
# ---------------------------------------------------------------------------

def _validate_script():
    """scripts/validate.py dosyasını modül olarak yükler (scripts bir paket değil)."""
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "scripts" / "validate.py"
    spec = importlib.util.spec_from_file_location("validate_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_compares_two_csv_files_and_passes(tmp_path, capsys):
    manual = tmp_path / "elle.csv"
    manual.write_text("video_id,sayan_kisi,baslangic_s,bitis_s,atim_sayisi,not\n"
                      "Kontrol 1.mp4,Ayşe,0,20,21,\n"
                      "Kontrol 2.mp4,Ayşe,0,20,11,\n"
                      "Kontrol 3.mp4,Ayşe,0,20,15,\n", encoding="utf-8")
    software = tmp_path / "sonuc.csv"
    software.write_text("video_id,bpm\nkontrol 1,62.0\nkontrol 2,32.5\nkontrol 3,46.0\n",
                        encoding="utf-8")
    code = _validate_script().main(["kalp", str(manual), "--sonuclar", str(software)])
    text = capsys.readouterr().out
    assert code == 0                                    # REQ-04 geçti
    assert "REQ-04 geçti" in text and "Pearson" in text


def test_script_matches_names_regardless_of_extension_and_case(tmp_path, capsys):
    manual = tmp_path / "elle.csv"
    manual.write_text("video_id,sayan_kisi,baslangic_s,bitis_s,atim_sayisi,not\n"
                      "LPlanLens20x Control 1,Ayşe,0,20,21,\n", encoding="utf-8")
    software = tmp_path / "sonuc.csv"
    software.write_text("video_id,bpm\nLPLANLENS20X CONTROL 1.mp4,62.0\n", encoding="utf-8")
    _validate_script().main(["kalp", str(manual), "--sonuclar", str(software)])
    assert "bulunamayan" not in capsys.readouterr().out


def test_script_fails_when_the_requirement_is_not_met(tmp_path, capsys):
    manual = tmp_path / "elle.csv"
    manual.write_text("video_id,sayan_kisi,baslangic_s,bitis_s,atim_sayisi,not\n"
                      "v1,Ayşe,0,20,20,\nv2,Ayşe,0,20,25,\nv3,Ayşe,0,20,30,\n", encoding="utf-8")
    software = tmp_path / "sonuc.csv"
    software.write_text("video_id,bpm\nv1,90\nv2,60\nv3,120\n", encoding="utf-8")
    code = _validate_script().main(["kalp", str(manual), "--sonuclar", str(software)])
    assert code == 1 and "KALDI" in capsys.readouterr().out
