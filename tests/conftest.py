# Testlerde ortak kullanılan sentetik veriler.
# Bilinen BPM'li yapay kalp sinyali ve kasılıp gevşeyen yapay bir kalp videosu üretilir.
# Yüzme testleri için 4x6 kuyucuklu yapay plaka videosu üretilir: bilinen yörüngelerde hareket eden
# küçük koyu lekeler, kenarlarda yapay parlama halkaları ve bazı kuyucuklarda hareketsiz/boş canlı.
# Böylece gerçek video beklemeden modüller test edilebilir.
#
# conftest.py'deki fixture'ları pytest bütün test dosyalarına otomatik olarak verir:
# bir test fonksiyonu parametre adı olarak fixture'ın adını yazdığında pytest onu çağırıp sonucu geçirir.
# Üreteçlerin kendisi tests/synthetic.py içindedir.

import pytest

from synthetic import make_heart_signal


@pytest.fixture
def heart_signal_factory():
    """İstenen ayarlarla yapay kalp sinyali üreten fonksiyonu verir.

    Kullanım:  def test_x(heart_signal_factory):
                   sig = heart_signal_factory(bpm=90, noise_std=0.5)
    """
    return make_heart_signal


@pytest.fixture
def heart_signal():
    """Referans videolara benzeyen hazır sinyal: 30 FPS, 2000 kare, 63 BPM, gürültü + kayma."""
    return make_heart_signal()
