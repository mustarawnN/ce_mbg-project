# Yüzme metrikleri (FUNC-04).
# Yörüngeden kuyucuk başına şunlar hesaplanır:
#   - ortalama ve azami yüzme hızı (mm/s)
#   - toplam kat edilen mesafe (mm)
#   - donma (hareketsizlik) süresi (s): hızın eşik altında kaldığı ardışık süre toplamı
#   - hareketsiz (immobil) mi: OECD 202'deki hareketsizlik tanımına göre bayrak
# Titreşimden doğan sahte hareketi azaltmak için konumlar önce hafifçe yumuşatılır.
# Hız ve donma eşikleri config.py içinden okunur.
# Sorumlu: Vahit
