# Her kuyucukta Daphnia'nın tespiti (FUNC-04).
# Arka plan modeli (kareler üzerinden medyan) çıkarılır, fark görüntüsü eşiklenir.
# Morfolojik temizlikten sonra beklenen boyuttaki (~180 piksel, config.py) en uygun leke seçilir.
# Kuyucuk başına bir canlı varsayılır; her karede kütle merkezi (centroid) koordinatı döndürülür.
# Canlı bulunamayan karelerde değer boş (NaN) bırakılır, takip modülü doldurur.
# Sorumlu: Vahit
