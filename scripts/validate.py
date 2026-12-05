# Doğrulama betiği.
# Kalp (REQ-04: Pearson r >= 0.90, hata <= 10 BPM):
#   Yazılımın BPM sonuçlarını MBG ekibinin elle saydığı değerlerle karşılaştırır.
#   Pearson r, ortalama mutlak hata ve Bland-Altman sınırlarını hesaplar.
# Yüzme (REQ-02: takip doğruluğu >= %90):
#   Yazılımın centroid koordinatlarını elle işaretlenmiş koordinatlarla kare kare karşılaştırır;
#   belirli bir piksel mesafesi içinde kalan karelerin oranını hesaplar.
# Yüzme (REQ-03: yanlış pozitif < %5):
#   Boş (yalnızca su dolu) plaka videolarında hareket tespit edilen kuyucuk-kare oranını hesaplar.
# Kullanım: python scripts/validate.py kalp sonuclar.csv elle_sayim.csv
#           python scripts/validate.py yuzme takip.csv elle_koordinat.csv
# Sorumlu: Mustafa (ölçüm ve istatistik), Vahit yüzme yer gerçeği formatını belirler
