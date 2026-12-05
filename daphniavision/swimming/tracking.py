# Kare kare takip (FUNC-04, REQ-02).
# Her kuyucuk için tespit edilen centroidler zaman sırasına dizilerek yörünge oluşturulur.
# Fiziksel olarak imkânsız sıçramalar (iki kare arasında azami hızdan büyük yer değişimi) elenir.
# Kısa kayıplar (birkaç kare) doğrusal aradeğerleme ile doldurulur; uzun kayıplar işaretlenir.
# Kuyucuk başına takip oranı (bulunan kare / toplam kare) güvenilirlik bilgisi olarak döndürülür.
# Zaman bilgisi sabit FPS varsayılmadan kare zaman damgalarından alınır (RSK-03).
# Sorumlu: Vahit
