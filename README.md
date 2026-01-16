# YOLOv8 Kavşak Trafik Yoğunluk Analizi

Bu proje, kavşak kameralarından alınan video görüntülerini kullanarak
YOLOv8 tabanlı nesne tespiti ile araç sayımı ve trafik yoğunluğu analizi
yapmak amacıyla geliştirilmiştir.

## Projede Yapılanlar
- YOLOv8 Nano, Small ve Medium modelleri ile araç tespiti
- ROI (Region of Interest) tabanlı filtreleme
- Araç sayısına göre yüzdesel trafik yoğunluğu hesaplama
- Anlık ve ortalama FPS (Inference FPS) ölçümü
- Modeller arası performans karşılaştırması (Benchmark)

## Kullanılan Teknolojiler
- Python
- Ultralytics YOLOv8
- OpenCV
- CUDA (GPU destekli çalışma)

## Dosyalar
- `main.py` : Trafik analizi ve benchmark işlemlerini yapan ana kod

> Not: Model dosyaları (.pt) ve video çıktıları bilinçli olarak
GitHub reposuna eklenmemiştir.
