"""
╔══════════════════════════════════════════════════════════════╗
║         BL242 Görüntü İşleme - Ödev 4                       ║
║   Türk İşaret Dili (TİD) - Temel Kelime Tanıma Sistemi      ║
║                                                              ║
║  Açıklama: MediaPipe Hands kullanarak gerçek zamanlı         ║
║  kamera görüntüsünde el hareketlerini analiz eder ve         ║
║  işaret dilindeki karşılığını ekranda gösterir.              ║
║                                                              ║
║  Kullanılan Teknolojiler:                                    ║
║    - Python 3.x                                              ║
║    - OpenCV (görüntü işleme ve kamera)                       ║
║    - MediaPipe (el landmark tespiti)                         ║
║    - NumPy (matematiksel işlemler)                           ║
║                                                              ║
║  Kurulum:                                                    ║
║    pip install opencv-python mediapipe numpy                 ║
╚══════════════════════════════════════════════════════════════╝
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import math

# ──────────────────────────────────────────────────────────────
# 1. MediaPipe Başlatma
#    Hands modülü: en fazla 2 el, minimum %70 güven eşiği
# ──────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,      # Gerçek zamanlı video modu
    max_num_hands=1,              # Tek el takibi (daha stabil)
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75
)


# ──────────────────────────────────────────────────────────────
# 2. Yardımcı Fonksiyon: Parmak Durumu
#
#    MediaPipe 21 landmark döndürür:
#      0=bilek, 4=baş ucu, 8=işaret ucu, 12=orta ucu,
#      16=yüzük ucu, 20=serçe ucu
#
#    Her parmak için: uç noktası, orta ekleme göre
#    yukarıdaysa "açık" (1), değilse "kapalı" (0)
#    Baş parmak: x ekseni üzerinden kontrol edilir
# ──────────────────────────────────────────────────────────────
def parmak_durumu_hesapla(lm, el_yonu):
    """
    Parametreler:
        lm       : MediaPipe landmark listesi (21 nokta)
        el_yonu  : "Right" veya "Left" (aynalı kamera için ters)
    Döndürür:
        [bas, isaret, orta, yuzuk, serce] → 1=açık, 0=kapalı
    """
    durum = []

    # Baş parmak: sağ el → uç solda mı? sol el → uç sağda mı?
    if el_yonu == "Right":
        durum.append(1 if lm[4].x < lm[3].x else 0)
    else:
        durum.append(1 if lm[4].x > lm[3].x else 0)

    # İşaret, Orta, Yüzük, Serçe: uç nokta pip'ten yukarıda mı?
    for tip_id, pip_id in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        durum.append(1 if lm[tip_id].y < lm[pip_id].y else 0)

    return durum  # [baş, işaret, orta, yüzük, serçe]


# ──────────────────────────────────────────────────────────────
# 3. İki Nokta Arası Mesafe (normalize edilmiş koordinat)
# ──────────────────────────────────────────────────────────────
def nokta_mesafe(p1, p2):
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)


# ──────────────────────────────────────────────────────────────
# 4. TİD Kelime Tanıma Fonksiyonu
#
#    Her hareket için parmak durumu + ek geometri kontrolleri
#    kullanılarak 10 temel TİD kelimesi tanınır.
#
#    Döndürür: (kelime, açıklama, renk_BGR)
# ──────────────────────────────────────────────────────────────
def tid_kelime_tani(durum, lm):
    bas, isaret, orta, yuzuk, serce = durum

    # ── MERHABA ──────────────────────────────────────────────
    # Tüm parmaklar açık (açık avuç = selamlama)
    if durum == [1, 1, 1, 1, 1]:
        return ("MERHABA 👋",
                "Selamlama / Hello",
                (50, 205, 50))   # Yeşil

    # ── EVET ─────────────────────────────────────────────────
    # Sadece baş parmak yukarı, diğerleri kapalı
    if durum == [1, 0, 0, 0, 0]:
        return ("EVET 👍",
                "Onaylıyorum / Yes",
                (255, 165, 0))   # Turuncu

    # ── HAYIR ────────────────────────────────────────────────
    # Baş parmak aşağı: baş kapalı (0), diğerleri de kapalı
    # Ek kontrol: baş parmak ucu, bilek noktasının altında mı?
    if durum == [0, 0, 0, 0, 0]:
        if lm[4].y > lm[0].y:   # Baş parmak aşağı baktığında
            return ("HAYIR 👎",
                    "Reddediyorum / No",
                    (0, 0, 220))  # Kırmızı
        else:
            return ("YUMRUK ✊",
                    "Güçlü / Kararlı",
                    (180, 0, 180))

    # ── TEŞEKKÜR ─────────────────────────────────────────────
    # İşaret + orta kapalı, baş + yüzük + serçe açık
    # (dudağa değip uzatmayı simüle eden en yakın statik poz)
    if durum == [1, 0, 0, 1, 1]:
        return ("TEŞEKKÜR 🙏",
                "Minnettarım / Thank you",
                (0, 215, 255))   # Altın sarısı

    # ── YARDIM ───────────────────────────────────────────────
    # Baş parmak + serçe açık, ortalar kapalı (yardım çağrısı)
    if durum == [1, 0, 0, 0, 1]:
        return ("YARDIM 🆘",
                "Yardıma ihtiyacım var / Help",
                (0, 100, 255))   # Turuncu-kırmızı

    # ── DUR ──────────────────────────────────────────────────
    # İşaret + orta + yüzük + serçe açık, baş kapalı
    if durum == [0, 1, 1, 1, 1]:
        return ("DUR ✋",
                "Dur / Bekle / Stop",
                (0, 60, 255))    # Kırmızı

    # ── ZAFER / BAŞARI ───────────────────────────────────────
    # Sadece işaret + orta açık (V işareti)
    if durum == [0, 1, 1, 0, 0]:
        return ("BAŞARI ✌️",
                "Zafer / Başardık / Victory",
                (255, 215, 0))   # Sarı

    # ── TELEFON ──────────────────────────────────────────────
    # Sadece baş parmak + serçe açık (telefon hareketi)
    # Ek kontrol: aralarındaki mesafe yeterince büyük mü?
    if durum == [1, 0, 0, 0, 1]:
        mesafe = nokta_mesafe(lm[4], lm[20])
        if mesafe > 0.25:
            return ("TELEFON 📞",
                    "Beni ara / Call me",
                    (147, 112, 219))  # Mor

    # ── OLMAZ / YASAK ────────────────────────────────────────
    # İşaret + serçe açık (boynuz/çapraz işareti)
    if durum == [0, 1, 0, 0, 1]:
        return ("OLMAZ ❌",
                "Yasak / Olmaz / No way",
                (0, 0, 180))    # Koyu kırmızı

    # ── SEVİYORUM ────────────────────────────────────────────
    # Baş + işaret + serçe açık (ILY işareti - ASL kökenli)
    if durum == [1, 1, 0, 0, 1]:
        return ("SEVİYORUM ❤️",
                "Seni seviyorum / I love you",
                (60, 20, 220))   # Pembe-kırmızı

    # Tanınamadı
    return None


# ──────────────────────────────────────────────────────────────
# 5. Ekran Üzerine Bilgi Kutusu Çizme
# ──────────────────────────────────────────────────────────────
def bilgi_kutusu_ciz(frame, kelime, aciklama, renk, guven_skoru):
    """
    Ekranın alt kısmına yarı saydam renkli bilgi kutusu çizer.
    Kelime büyük, açıklama küçük font ile gösterilir.
    """
    h, w = frame.shape[:2]
    kutu_y = h - 130

    # Yarı saydam arka plan
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, kutu_y), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Sol kenar renkli çizgi
    cv2.rectangle(frame, (0, kutu_y), (8, h), renk, -1)

    # Güven çubuğu (sağ üst)
    cubuk_w = int(guven_skoru * 150)
    cv2.rectangle(frame, (w - 160, kutu_y + 10), (w - 10, kutu_y + 28), (60, 60, 60), -1)
    cv2.rectangle(frame, (w - 160, kutu_y + 10), (w - 160 + cubuk_w, kutu_y + 28), renk, -1)
    cv2.putText(frame, f"Guven: %{int(guven_skoru*100)}",
                (w - 160, kutu_y + 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    # Kelime metni
    cv2.putText(frame, kelime,
                (20, kutu_y + 55),
                cv2.FONT_HERSHEY_DUPLEX, 1.4, renk, 2, cv2.LINE_AA)

    # Açıklama metni
    cv2.putText(frame, aciklama,
                (20, kutu_y + 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 1, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────
# 6. Üst Bilgi Çubuğu
# ──────────────────────────────────────────────────────────────
def ust_bilgi_ciz(frame, fps, el_algilandi):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 45), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    cv2.putText(frame, "TID - Isaret Dili Tanima Sistemi",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)

    durum_renk = (0, 220, 0) if el_algilandi else (0, 0, 200)
    durum_yazi = "EL ALGILANDI" if el_algilandi else "EL BEKLENIYOR..."
    cv2.putText(frame, durum_yazi,
                (w - 250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, durum_renk, 1)

    cv2.putText(frame, f"FPS: {fps:.0f}",
                (w - 350, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)


# ──────────────────────────────────────────────────────────────
# 7. Yardım Paneli (H tuşuna basınca)
# ──────────────────────────────────────────────────────────────
YARDIM_HAREKETLER = [
    ("Tum parmaklar acik",    "MERHABA"),
    ("Basparmak yukari",      "EVET"),
    ("Yumruk + basparmak asagi", "HAYIR"),
    ("Bas+yuzuk+serce acik",  "TESEKKUR"),
    ("Bas+serce acik",        "YARDIM"),
    ("Isaret+orta acik (V)",  "BASARI"),
    ("Isaret+serce acik",     "OLMAZ"),
    ("Bas+isaret+serce acik", "SEVIYORUM"),
    ("4 parmak acik (bas kapali)", "DUR"),
    ("Bas+serce (genis)",     "TELEFON"),
]

def yardim_paneli_ciz(frame):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (30, 50), (w - 30, h - 50), (20, 20, 40), -1)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
    cv2.rectangle(frame, (30, 50), (w - 30, h - 50), (100, 100, 200), 2)

    cv2.putText(frame, "HAREKET REFERANS TABLOSU",
                (60, 85), cv2.FONT_HERSHEY_DUPLEX, 0.75, (200, 200, 255), 1)

    for i, (hareket, kelime) in enumerate(YARDIM_HAREKETLER):
        y = 120 + i * 38
        cv2.putText(frame, hareket, (60, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(frame, f"-> {kelime}", (360, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 220, 120), 1)

    cv2.putText(frame, "Kapatmak icin tekrar H'ya basin",
                (60, h - 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)


# ──────────────────────────────────────────────────────────────
# 8. Ana Program Döngüsü
# ──────────────────────────────────────────────────────────────
def main():
    # Kamerayı aç (0 = varsayılan kamera)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[HATA] Kamera açılamadı! Kamera bağlantısını kontrol edin.")
        return

    # Kamera çözünürlüğü
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Durum değişkenleri
    onceki_zaman     = time.time()
    son_kelime       = None
    son_renk         = (255, 255, 255)
    son_aciklama     = ""
    kararli_sayac    = 0       # Aynı hareketin kaç kare üst üste göründüğü
    KARARLILIK_ESIGI = 8       # Kararlı tanıma için gereken minimum kare
    yardim_goster    = False   # H tuşu durumu

    print("=" * 55)
    print("  TİD - Türk İşaret Dili Tanıma Sistemi Başlatıldı")
    print("=" * 55)
    print("  Q veya ESC : Programdan çık")
    print("  H          : Hareket referans tablosunu göster/gizle")
    print("=" * 55)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[HATA] Kare okunamadı.")
            break

        # Görüntüyü aynala (selfie modu - daha doğal kullanım)
        frame = cv2.flip(frame, 1)

        # FPS hesapla
        simdi = time.time()
        fps = 1.0 / (simdi - onceki_zaman + 1e-6)
        onceki_zaman = simdi

        # BGR → RGB (MediaPipe RGB bekler)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        sonuc = hands.process(rgb_frame)
        rgb_frame.flags.writeable = True

        el_algilandi = False

        # ── El(ler) tespit edildi ──────────────────────────
        if sonuc.multi_hand_landmarks and sonuc.multi_handedness:
            el_algilandi = True

            for hand_lm, hand_info in zip(
                    sonuc.multi_hand_landmarks,
                    sonuc.multi_handedness):

                # El yönü (MediaPipe aynalı kamerada "Right"/"Left" verir)
                el_yonu = hand_info.classification[0].label
                guven   = hand_info.classification[0].score

                # Landmark'ları çiz (yeşil noktalar + bağlantı çizgileri)
                mp_draw.draw_landmarks(
                    frame,
                    hand_lm,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style()
                )

                lm = hand_lm.landmark  # 21 landmark listesi

                # Parmak durumlarını hesapla
                durum = parmak_durumu_hesapla(lm, el_yonu)

                # TİD kelimesini tanı
                sonuc_tani = tid_kelime_tani(durum, lm)

                if sonuc_tani:
                    kelime, aciklama, renk = sonuc_tani

                    # Kararlılık kontrolü: aynı kelime üst üste geliyorsa onayla
                    if kelime == son_kelime:
                        kararli_sayac = min(kararli_sayac + 1, KARARLILIK_ESIGI + 5)
                    else:
                        kararli_sayac = 0
                        son_kelime    = kelime
                        son_aciklama  = aciklama
                        son_renk      = renk

                    # Kararlı tanıma → bilgi kutusunu göster
                    if kararli_sayac >= KARARLILIK_ESIGI:
                        bilgi_kutusu_ciz(frame, son_kelime, son_aciklama,
                                         son_renk, guven)
                else:
                    # Tanınamayan pozisyonda sayacı sıfırla
                    kararli_sayac = max(0, kararli_sayac - 2)

                    # Eski kelime göstermeye devam et (geçiş sırasında titreme azaltır)
                    if kararli_sayac > 2 and son_kelime:
                        bilgi_kutusu_ciz(frame, son_kelime, son_aciklama,
                                         son_renk, guven)

        # Üst bilgi çubuğu
        ust_bilgi_ciz(frame, fps, el_algilandi)

        # Yardım paneli (H tuşu)
        if yardim_goster:
            yardim_paneli_ciz(frame)

        # Alt köşe kısa komut ipucu
        h_frame = frame.shape[0]
        cv2.putText(frame, "H: Yardim | Q/ESC: Cikis",
                    (10, h_frame - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1)

        # Pencereyi göster
        cv2.imshow("TID Isaret Dili Tanima - BL242", frame)

        # Klavye kontrolleri
        tus = cv2.waitKey(1) & 0xFF
        if tus in (ord('q'), ord('Q'), 27):   # Q veya ESC → çık
            print("\n[BİLGİ] Program kapatılıyor...")
            break
        elif tus in (ord('h'), ord('H')):      # H → yardım paneli
            yardim_goster = not yardim_goster

    # Kaynakları serbest bırak
    cap.release()
    cv2.destroyAllWindows()
    print("[BİLGİ] Kamera ve pencere kapatıldı. İyi günler!")


# ──────────────────────────────────────────────────────────────
# Program Giriş Noktası
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
