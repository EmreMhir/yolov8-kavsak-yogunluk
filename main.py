import cv2 # type: ignore
import time
import numpy as np # type: ignore
import torch # type: ignore
from ultralytics import YOLO # type: ignore
from collections import deque

# =====================
# 1. AYARLAR (Dosya İsimlerine Dikkat)
# =====================
VIDEO_PATH = "yeni_video.mp4"   # Senin klasöründeki video adı
MODEL_PATH = "best.pt"          # Modelin adı
OUTPUT_PATH = "sonuc_videosu.mp4" # Kaydedilecek video

# =====================
# EKRAN (PORTRAIT MODU)
# =====================
OUT_W, OUT_H = 720, 1280

# =====================
# MODEL AYARLARI
# =====================
IMGSZ = 448          
CONF = 0.50          
IOU = 0.50
MAX_ARAC_KAPASITESI = 40   # 40 araç = %100 yoğunluk

# =====================
# GRAFİK AYARLARI
# =====================
ROI_POLY = np.array([
    [0, 380],
    [720, 380],
    [720, 1000],
    [0, 1000],
], dtype=np.int32)

BOX_COLOR = (0, 255, 0)   # Yeşil kutular
BLUR_SEVIYESI = (15, 15)  # Cam efekti bulanıklığı
grafik_verisi = deque(maxlen=60)

# =====================
# YARDIMCI FONKSİYONLAR
# =====================
def fit_to_portrait(frame):
    """Videoyu dikey formata (720x1280) oturtur."""
    h, w = frame.shape[:2]
    scale = min(OUT_W / w, OUT_H / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((OUT_H, OUT_W, 3), dtype=np.uint8)
    x0 = (OUT_W - nw) // 2
    y0 = (OUT_H - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas

def draw_glass_panel(img, x, y, w, h, border_color):
    """Estetik cam panel çizer."""
    sub_img = img[y:y+h, x:x+w]
    if sub_img.shape[0] == 0 or sub_img.shape[1] == 0: return

    # Bulanıklık ve Karartma
    blurred = cv2.GaussianBlur(sub_img, BLUR_SEVIYESI, 0)
    rect = np.full_like(blurred, (20, 20, 25)) # Koyu gri arka plan
    blended = cv2.addWeighted(blurred, 0.4, rect, 0.6, 0)
    img[y:y+h, x:x+w] = blended

    # Çerçeve
    cv2.rectangle(img, (x, y), (x+w, y+h), border_color, 1)
    
    # Köşe Süsleri
    l = 15
    cv2.line(img, (x, y), (x + l, y), border_color, 2)
    cv2.line(img, (x, y), (x, y + l), border_color, 2)
    cv2.line(img, (x+w, y+h), (x+w - l, y+h), border_color, 2)
    cv2.line(img, (x+w, y+h), (x+w, y+h - l), border_color, 2)

def draw_dashboard(img, arac_sayisi, yogunluk, fps_value, grafik):
    px, py, pw, ph = 30, 30, 340, 250  # Panel konumu

    # Yoğunluğa göre renk değiştir
    color = (0, 255, 100) # Yeşil
    if yogunluk > 50: color = (0, 255, 255) # Sarı
    if yogunluk > 75: color = (0, 0, 255)   # Kırmızı

    draw_glass_panel(img, px, py, pw, ph, border_color=color)

    # Başlık
    cv2.putText(img, "TRAFFIC MONITOR", (px + 15, py + 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2, cv2.LINE_AA)

    # Veriler
    # Sol: Araç Sayısı
    cv2.putText(img, "Arac", (px + 15, py + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.putText(img, str(arac_sayisi), (px + 15, py + 140), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 255, 255), 5, cv2.LINE_AA)

    # Sağ: Yoğunluk
    cv2.putText(img, "Yogunluk", (px + 180, py + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.putText(img, f"%{yogunluk}", (px + 180, py + 140), cv2.FONT_HERSHEY_SIMPLEX, 2.0, color, 5, cv2.LINE_AA)

    # Grafik (Sparkline)
    if len(grafik) > 2:
        gx, gy, gw, gh = px + 15, py + 170, pw - 30, 40
        cv2.line(img, (gx, gy + gh), (gx + gw, gy + gh), (80, 80, 80), 1)
        
        points = []
        for i, val in enumerate(grafik):
            x = gx + int((i / (len(grafik)-1)) * gw)
            y = gy + gh - int((val / 100) * gh)
            points.append((x, y))
            
        for i in range(1, len(points)):
            cv2.line(img, points[i-1], points[i], color, 2, cv2.LINE_AA)

    # FPS
    cv2.putText(img, f"FPS: {fps_value:.1f}", (px + 15, py + 235), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 255, 150), 1, cv2.LINE_AA)

# =====================
# ANA PROGRAM
# =====================
def main():
    # 1. Cihaz Seçimi (GPU varsa GPU, yoksa CPU)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Sistem başlatılıyor... Kullanılan cihaz: {device.upper()}")

    # 2. Dosya Kontrolü
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"HATA: '{VIDEO_PATH}' dosyası bulunamadı! İsmi doğru mu?")
        return

    # 3. Model Yükleme
    print(f"Model yükleniyor: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    model.to(device)

    # 4. Video Kaydedici Hazırlığı
    # Orijinal video FPS değerini al
    fps_in = cap.get(cv2.CAP_PROP_FPS) 
    if fps_in == 0: fps_in = 30.0
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps_in, (OUT_W, OUT_H))

    # ROI Ayarı
    xs = ROI_POLY[:, 0]
    ys = ROI_POLY[:, 1]
    rx1, rx2 = int(xs.min()), int(xs.max())
    ry1, ry2 = int(ys.min()), int(ys.max())

    frame_count = 0
    start_time = time.time()

    print("İşlem başlıyor. Pencere açılacak, aynı zamanda kayıt yapılıyor...")

    while True:
        loop_start = time.time()
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1

        # 1. Dikey Formata Çevir
        portrait_frame = fit_to_portrait(frame)

        # 2. ROI Kes (Sadece burayı analiz et)
        roi_crop = portrait_frame[ry1:ry2, rx1:rx2]
        if roi_crop.size == 0: continue

        # 3. Model Tahmini
        results = model.predict(
            source=roi_crop,
            imgsz=IMGSZ,
            conf=CONF,
            iou=IOU,
            device=device,
            verbose=False
        )

        arac_sayisi = 0
        r = results[0]
        
        # 4. Çizim İşlemleri
        if r.boxes is not None:
            for box in r.boxes:
                # Koordinatları al
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Koordinatları ana resme göre düzelt (Offset ekle)
                ax1, ay1 = x1 + rx1, y1 + ry1
                ax2, ay2 = x2 + rx1, y2 + ry1

                arac_sayisi += 1
                cv2.rectangle(portrait_frame, (ax1, ay1), (ax2, ay2), BOX_COLOR, 2)

        # 5. Veri Hesaplama
        yogunluk = int(min((arac_sayisi / MAX_ARAC_KAPASITESI) * 100.0, 100.0))
        grafik_verisi.append(yogunluk)

        # FPS Hesapla
        elapsed = time.time() - start_time
        avg_fps = frame_count / elapsed if elapsed > 0 else 0

        # 6. Paneli Çiz
        draw_dashboard(portrait_frame, arac_sayisi, yogunluk, avg_fps, grafik_verisi)

        # 7. Ekranda Göster ve Dosyaya Kaydet
        cv2.imshow("Trafik Analizi (Kapatmak icin Q)", portrait_frame)
        out_writer.write(portrait_frame) # <--- İŞTE KAYIT BURADA YAPILIYOR

        # Çıkış
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("İşlem kullanıcı tarafından durduruldu.")
            break

    # Temizlik
    cap.release()
    out_writer.release()
    cv2.destroyAllWindows()
    print(f"✅ İşlem tamamlandı! Videonuz şuraya kaydedildi: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()