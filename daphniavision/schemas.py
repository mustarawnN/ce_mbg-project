# Modüller arası veri yapıları (arayüz sözleşmesi).
# ExperimentMeta: formdan girilen deney bilgileri (analiz türü: yüzme/kalp, madde, doz, sıcaklık, yaş, bekleme süresi...).
# PreprocessedVideo: Ali -> Vahit (yüzme) ve Mustafa (kalp)
#                    (sabitlenmiş kareler, FPS, kare zaman damgaları, kalite bayrakları).
#
# Yüzme analizi (Vahit):
# WellLayout: 24 kuyucuğun etiketi A1..D6, merkezi, yarıçapı, maskesi, piksel/mm ölçeği.
# Trajectory: kuyucuk başına kare kare centroid koordinatları, zaman damgaları, takip oranı.
# LocomotionMetrics: Vahit -> site/rapor (kuyucuk başına hız mm/s, mesafe mm, donma süresi s, hareketsizlik bayrağı).
#
# Kalp analizi (Mustafa):
# HeartSignal: kalp sinyali, ROI maskesi, ısı haritası.
# HeartMetrics: Mustafa -> site/rapor (BPM, atım sayısı, ritim metrikleri, güvenilirlik).
#
# GroupComparison: Vahit -> site/rapor (grup ortalamaları, yüzde değişim, test sonucu, EC50 ve eğri).
# AnalysisResult: tek bir videonun tüm analiz sonucu (türüne göre HeartMetrics veya LocomotionMetrics listesi).
# Bu dosya değiştirilmeden önce ekiple konuşulmalı; herkesin kodu buna bağlıdır.
# Sorumlu: Ali
