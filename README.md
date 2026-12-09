# DaphniaVision

*Daphnia magna* videolarından iki şeyi otomatik ölçen web tabanlı karar destek platformu:

- **Yüzme davranışı:** 24 kuyucuklu plaka videosundan kuyucuk başına yüzme hızı, kat edilen mesafe ve donma (hareketsizlik) süresi
- **Kalp:** mikroskop videosundan kalp atım hızı (BPM), atım sayısı ve ritim düzeni

Toksik madde dozlarının etkisi kontrol grubuyla karşılaştırılır, doz-yanıt eğrisi (EC50) çıkarılır ve PDF/CSV rapor üretilir.

Disiplinlerarası Tasarım Projesi — Takım 19

## Kurulum (adım adım)

Aşağıdaki adımlar yalnızca **bir kez** yapılır. Komutlar Windows'ta **PowerShell**'e, macOS/Linux'ta **Terminal**'e yazılır.

### 1. Gerekli programlar

| Program | Neden | Nasıl kurulur |
|---|---|---|
| **Python 3.11 veya üstü** (3.13 önerilir) | Projenin dili | [python.org/downloads](https://www.python.org/downloads/) — Windows'ta kurulumun ilk ekranında **"Add python.exe to PATH"** kutusunu işaretleyin |
| **Git** | Kodu indirmek ve göndermek | [git-scm.com](https://git-scm.com/downloads) — varsayılan ayarlarla kurun |
| **FFmpeg** | Videoları sabit FPS'e çevirmek (pip ile gelmez) | Aşağıya bakın |
| **VS Code** (isteğe bağlı) | Kod yazmak | [code.visualstudio.com](https://code.visualstudio.com/) + "Python" eklentisi |

FFmpeg kurulumu:

```powershell
# Windows (PowerShell)
winget install ffmpeg
```

```bash
# macOS
brew install ffmpeg
# Ubuntu / Debian
sudo apt install ffmpeg
```

Kurulumdan sonra **terminali kapatıp yeniden açın**, sonra kontrol edin. Üçü de sürüm numarası yazdırmalıdır:

```bash
python --version
git --version
ffmpeg -version
```

> macOS/Linux'ta `python` yerine `python3` yazmanız gerekebilir.

### 2. Projeyi indirin

```bash
git clone https://github.com/mustarawnN/ce_mbg-project.git
cd ce_mbg-project
```

### 3. Sanal ortam (venv) oluşturun

Sanal ortam, projenin kütüphanelerini bilgisayarınızdaki diğer Python projelerinden ayırır. `.venv` klasörü proje içinde oluşur ve Git'e yüklenmez.

```bash
python -m venv .venv
```

### 4. Sanal ortamı etkinleştirin

**Her yeni terminal açtığınızda** bu adımı tekrarlayın.

```powershell
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Başarılı olursa satırın başında `(.venv)` yazar.

> **Windows'ta "running scripts is disabled on this system" hatası alırsanız** bir kez şunu çalıştırıp tekrar deneyin:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```
> Komut İstemi (cmd) kullanıyorsanız: `.venv\Scripts\activate.bat`

### 5. Kütüphaneleri kurun

`(.venv)` görünürken:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Bu komut OpenCV, NumPy, SciPy, scikit-image, pandas, matplotlib, plotly, fpdf2, Streamlit ve pytest'i kurar (birkaç dakika sürebilir).

### 6. Kurulumu kontrol edin

```bash
python -c "import cv2, numpy, scipy, skimage, pandas, matplotlib, plotly, fpdf, streamlit; print('Kurulum tamam, OpenCV', cv2.__version__)"
pytest
```

İlk komut `Kurulum tamam` yazmalıdır. Kod henüz yazılmadığı için `pytest` şimdilik `no tests ran` diyebilir; bu normaldir.

### 7. VS Code ayarı (isteğe bağlı)

Proje klasörünü VS Code'da açın → `Ctrl+Shift+P` → **Python: Select Interpreter** → `.venv` olanı seçin. Böylece VS Code'un terminali sanal ortamı otomatik açar.

### Sık karşılaşılan sorunlar

| Hata | Çözüm |
|---|---|
| `python` bulunamadı / Microsoft Store açılıyor | Python'u python.org'dan "Add to PATH" işaretli kurun; Windows Ayarlar → Uygulamalar → Gelişmiş uygulama ayarları → **Uygulama yürütme diğer adları**'ndan `python.exe` kısayollarını kapatın |
| `pip` bulunamadı | `python -m pip install -r requirements.txt` şeklinde çalıştırın |
| `ModuleNotFoundError: No module named 'cv2'` | Sanal ortam etkin değil; 4. adımı yapın (`(.venv)` yazısını kontrol edin) |
| `ffmpeg` bulunamadı | Kurduktan sonra terminali (gerekirse VS Code'u) kapatıp açın |
| Yeni kütüphane eklendi (`requirements.txt` değişti) | `git pull` sonrası `pip install -r requirements.txt` komutunu tekrar çalıştırın |

## Çalıştırma

Sanal ortam etkinken (`(.venv)`), proje klasöründe:

```bash
streamlit run app/Home.py                         # web paneli (tarayıcıda http://localhost:8501 açılır)
pytest                                            # testler
python scripts/batch_analyze.py data/raw          # klasördeki videoları toplu analiz
python scripts/validate.py kalp data/processed/sonuclar.csv data/ground_truth/elle_sayim.csv
python scripts/validate.py yuzme data/processed/takip.csv data/ground_truth/elle_koordinat.csv
```

Yeni bir kütüphane eklerseniz `requirements.txt` dosyasına da yazın ve ekibe haber verin.

## Analiz Akışı

**Yüzme analizi** (24 kuyucuklu plaka, 3 dk, 30 FPS)

```
Video ─► [Ali] ön işleme ─► [Vahit] kuyucuk + takip + yüzme metrikleri ─► [Vahit] grup / EC50 ─► [Ali] Site / DB / PDF
          FFmpeg (sabit FPS)    24 kuyucuk tespiti, %10 kenar maskesi          kontrol-doz karşılaştırma
          kalite kontrol        centroid tespiti, takip, piksel/mm             doz-yanıt eğrisi
                                hız (mm/s), mesafe (mm), donma süresi (s)
```

**Kalp analizi** (mikroskop, 20 s, 60 FPS)

```
Video ─► [Ali] ön işleme ─► [Mustafa] kalp tespiti + sinyal analizi ─► [Vahit] grup / EC50 ─► [Ali] Site / DB / PDF
          FFmpeg (sabit FPS)    FFT ısı haritası, ROI (oto / elle)
          kalite kontrol        sinyal çıkarma, band-pass filtre
          CLAHE, sabitleme      BPM, atım sayısı, ritim (CV, RMSSD, duraksama)
```

Modüller arası veri yapıları `daphniavision/schemas.py` dosyasında tanımlıdır. **Bu dosyayı değiştirmeden önce ekiple konuşun.**

## Görev Dağılımı

Her kişi bir hattın **baştan sona** sahibidir: analiz kodu, o hattın web sayfası ve testleri. Böylece herkesin iş yükü yakın olur ve iki kişi aynı dosyada çakışmaz. (Ödev raporlarındaki görev dağılımı temsilidir; geçerli olan bu tablodur.)

| Kişi | Sorumlu olduğu hat | Analiz kodu | Web sayfası | Testler ve betikler |
|---|---|---|---|---|
| **Ali** (Sistem ve Mimari) | Ortak altyapı: ön işleme, veri, rapor, entegrasyon | `preprocessing/` (video_io, quality, enhance, stabilize), `pipeline.py`, `schemas.py`, `config.py`, `storage/`, `reporting/` | `Home.py`, `1_Video_Yukle.py`, `5_Deney_Gecmisi.py` | `test_preprocessing.py`, `batch_analyze.py`, Dockerfile |
| **Vahit** (Görüntü İşleme) | Yüzme hattı + grup karşılaştırma | `swimming/` (wells, masking, detection, tracking, calibration, locomotion), `analysis/stats.py`, `analysis/dose_response.py` | `2_Yuzme_Sonucu.py`, `4_Karsilastirma.py` | `test_swimming.py`, `test_stats.py` |
| **Mustafa** (Algoritma ve Analitik) | Kalp hattı + doğrulama | `heart/` (heatmap, roi, signal_extract), `analysis/` (filtering, bpm, rhythm, quality_score) | `3_Kalp_Sonucu.py` | `test_heart.py`, `test_analysis.py`, `validate.py` |

Ortak sorumluluklar:

- `config.py`'ye herkes kendi modülünün ayarlarını ekler (Ali gözden geçirir).
- `app/components/` ortak arayüz parçalarıdır; ihtiyaç duyan ekler, çakışmamak için önce ekibe haber verir.
- PDF rapora (`reporting/`) girecek grafikleri her hattın sahibi hazırlar, Ali rapora yerleştirir.
- 12. haftadaki çapraz doğrulama (elle sayım / elle işaretleme karşılaştırması) MBG ekibiyle birlikte üç kişi yapar.

## Kurallar

- `app/` içinde analiz kodu yazılmaz; sayfalar yalnızca `daphniavision` paketini çağırır.
- Videolar Git'e yüklenmez (`data/` klasörü `.gitignore`'da). Ortak Drive klasörü kullanılır.
- Her modül kendi dalında (branch) geliştirilir: `feature/preprocessing`, `feature/swimming`, `feature/heart`, `feature/stats` ...
- Her fonksiyon için `tests/` altında test yazılır. Henüz yazılmamış fonksiyonların testleri **atlanır (skip)**, başarısız sayılmaz.
- Sabit sayılar (filtre bandı, eşikler) `config.py` içinde tutulur.

## Çekim Standardı (MBG ekibi için)

**Kalp videosu (mikroskop)**

Ayrıntılı rehber, gerekçeleri ve kontrol listesiyle: [docs/kalp_videosu_cekim_rehberi.txt](docs/kalp_videosu_cekim_rehberi.txt)

- En az **30 FPS** (tercihen 60), sabit kare hızı
- En az **20 saniye**, mümkünse **60 saniye** kayıt (20 sn ±3 BPM, 60 sn ±1 BPM)
- Otomatik pozlama, otomatik odak ve otomatik beyaz dengesi **kapalı**; sabit, titremeyen ışık
- Bütün videolarda **aynı objektif** (referans videolar 20×); kalp kadraj genişliğinin en az ~1/5'i
- Canlı sabitlenmiş, yan (lateral) pozisyonda, kalp kadrajın ortasında; odak kalbin duvarında
- Sabitleme sonrası bekleme süresi her videoda aynı; sıcaklık sabit ve not edilmiş
- Kayıt sırasında mikroskoba / lama dokunulmaz
- **Orijinal dosya** gönderilir: kesilmez, düzenlenmez; WhatsApp ile değil Drive / USB ile

**Yüzme videosu (24 kuyucuklu plaka)**

- **1080p, 30 FPS**, sabit kare hızı
- **3 dakika** kayıt
- Plakanın tamamı kadrajda, telefon plakaya mümkün olduğunca dik; bilekler/dirsekler tezgâha dayalı
- Telefon flaşının üzerine ince beyaz kâğıt (parlamayı yaymak için), otomatik pozlama ve odak **kapalı**
- Kuyucuklar tam dolu (menisküs gölgesini azaltmak için), kuyucuk başına bir canlı
- Doğrulama için ayrıca **boş (yalnızca su dolu) plaka** videoları çekilir (REQ-03)

**Her video için** deney bilgileri: dosya adı, tarih, çeken kişi, grup (kontrol/deney), madde ve doz (birimiyle), maddede kalma süresi, sıcaklık, yaş/boy, sabitleme yöntemi ve sonrası bekleme süresi, objektif/kamera/FPS, tekrar no, not; yüzme videolarında kuyucuk–doz eşleşmesi (plaka şeması)



daphniavision/                      ← GitHub repo kökü
│
├── daphniavision/                  ← Analiz paketi (arayüzden bağımsız)
│   ├── __init__.py
│   ├── config.py                   # Filtre bandı, FPS, eşikler gibi ortak ayarlar  [Ali, herkes ekler]
│   ├── schemas.py                  # Modüller arası veri yapıları (dataclass)   [Ali]
│   ├── pipeline.py                 # Tüm adımları sırayla çalıştıran ana akış   [Ali]
│   │
│   ├── preprocessing/                                                         [Ali]
│   │   ├── video_io.py             # FFmpeg dönüşümü, video okuma, FPS/süre bilgisi
│   │   ├── quality.py              # Bulanıklık, pozlama, kadraj kaçışı kontrolü
│   │   ├── enhance.py              # CLAHE
│   │   └── stabilize.py            # ECC / phaseCorrelate ile sabitleme
│   │
│   ├── heart/                                                                 [Mustafa]
│   │   ├── heatmap.py              # Piksel bazlı FFT ısı haritası
│   │   ├── roi.py                  # Otomatik ROI seçimi + elle seçim desteği
│   │   └── signal_extract.py       # Ortalama parlaklık / kare farkı / optik akış
│   │
│   ├── swimming/                                                              [Vahit]
│   │   ├── wells.py                # 24 kuyucuğun tespiti, 4x6 ızgara, A1..D6
│   │   ├── masking.py              # Kuyucuk kenarındaki %10'luk parlama maskesi
│   │   ├── detection.py            # Arka plan çıkarma, canlının centroid'i
│   │   ├── tracking.py             # Kare kare takip, kayıp kare doldurma
│   │   ├── calibration.py          # Piksel -> mm ölçeği
│   │   └── locomotion.py           # Hız, mesafe, donma süresi
│   │
│   ├── analysis/                                                    [Mustafa, Vahit]
│   │   ├── filtering.py            # Trend kaldırma, band-pass
│   │   ├── bpm.py                  # FFT/Welch BPM, atım sayısı
│   │   ├── rhythm.py               # Atım aralığı, SD, CV, RMSSD, atlanan atım
│   │   ├── quality_score.py        # Sonucun güvenilirlik skoru
│   │   ├── stats.py                # Grup karşılaştırma, ANOVA/Kruskal         [Vahit]
│   │   └── dose_response.py        # Doz-yanıt eğrisi ve EC50                  [Vahit]
│   │
│   ├── storage/                                                               [Ali]
│   │   ├── db.py                   # SQLite bağlantısı ve sorgular
│   │   └── models.sql              # Tablo şeması (deney, video, sonuç)
│   │
│   └── reporting/                                                             [Ali]
│       ├── plots.py                # Rapor için Matplotlib grafikleri
│       └── pdf_report.py           # fpdf2 ile PDF üretimi
│
├── app/                            ← Streamlit web arayüzü
│   ├── Home.py                     # Giriş sayfası
│   ├── pages/
│   │   ├── 1_Video_Yukle.py        # Yükleme + deney bilgisi formu             [Ali]
│   │   ├── 2_Yuzme_Sonucu.py       # Kuyucuklar, yörüngeler, hız/donma tablosu [Vahit]
│   │   ├── 3_Kalp_Sonucu.py        # Isı haritası, ROI düzeltme, BPM grafikleri [Mustafa]
│   │   ├── 4_Karsilastirma.py      # Kontrol-doz, % değişim, EC50              [Vahit]
│   │   └── 5_Deney_Gecmisi.py      # Eski deneyleri listeleme                  [Ali]
│   └── components/                 # Ortak arayüz parçaları (grafik, kart, form)
│
├── tests/                          ← Herkes kendi modülünün testini yazar
│   ├── test_preprocessing.py                                                 [Ali]
│   ├── test_heart.py                                                         [Mustafa]
│   ├── test_swimming.py            # Sentetik plaka videosuyla takip testi     [Vahit]
│   ├── test_stats.py               # Yüzde değişim, grup testi, EC50          [Vahit]
│   ├── test_analysis.py            # Sentetik sinüs sinyalleriyle BPM testi    [Mustafa]
│   └── fixtures/                   # Küçük örnek videolar ve sinyaller
│
├── data/                           ← Git'e YÜKLENMEZ (.gitignore)
│   ├── raw/                        # MBG'den gelen orijinal videolar
│   ├── processed/                  # FFmpeg ile dönüştürülmüş videolar
│   ├── ground_truth/               # Elle sayılan atımlar, elle işaretlenen koordinatlar (CSV)
│   └── daphniavision.db            # SQLite veritabanı
│
├── notebooks/                      # Deneme ve keşif çalışmaları (Jupyter)
├── scripts/
│   ├── batch_analyze.py            # Klasördeki tüm videoları toplu analiz     [Ali]
│   └── validate.py                 # Elle sayım/işaretleme ile karşılaştırma   [Mustafa]
├── docs/                           # Mimari şeması, haftalık raporlar, ödevler
│
├── requirements.txt                # Kütüphane listesi ve sürümleri
├── .gitignore
├── Dockerfile                      # İsteğe bağlı
└── README.md                       # Kurulum ve çalıştırma talimatı
