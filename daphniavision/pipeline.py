# Tüm analiz adımlarını sırayla çalıştıran ana akış.
# Analiz türüne göre iki kol vardır:
#   Kalp:  video -> ön işleme -> kalp tespiti -> sinyal çıkarma -> filtre -> BPM ve ritim -> sonuç.
#   Yüzme: video -> ön işleme -> kuyucuk tespiti -> kenar maskeleme -> canlı tespiti -> takip
#          -> piksel/mm ölçeği -> hız, mesafe, donma süresi -> sonuç.
# Site, toplu analiz betiği ve testler yalnızca buradaki run() fonksiyonunu çağırır.
# Sitedeki ilerleme çubuğu için ilerleme bilgisi de buradan gönderilir.
# Sorumlu: Ali
