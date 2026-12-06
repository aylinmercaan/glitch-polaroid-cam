import cv2
from collections import deque
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import time
import numpy as np
import math
from datetime import datetime
import os

cap = cv2.VideoCapture(0)

DEBUG = True
GECIKME_B = 0
GECIKME_G = 5
GECIKME_R = 15
TAMPON_BOYU = max(GECIKME_R, GECIKME_G, GECIKME_B) + 1

tampon = deque(maxlen=TAMPON_BOYU)
maske_tampon = deque(maxlen=TAMPON_BOYU)

BASE_OPTIONS = mp_python.BaseOptions(model_asset_path="selfie_segmenter_landscape.tflite")
options = vision.ImageSegmenterOptions(
    base_options=BASE_OPTIONS,
    running_mode=vision.RunningMode.VIDEO,
    output_confidence_masks=True
    )

segmenter = vision.ImageSegmenter.create_from_options(options)

hand_options = vision.HandLandmarkerOptions(
    base_options = mp_python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode = vision.RunningMode.VIDEO,
    num_hands=2
    )

detector = vision.HandLandmarker.create_from_options(hand_options)

def hayalet_kanal(gecikme, kanal_no):
    eski_kare = tampon[-1 - gecikme]
    eski_maske = maske_tampon[-1 - gecikme][:, : ,0]
    simdi = tampon[-1]
    sonuc = eski_maske * eski_kare[:, :, kanal_no] + (1 - eski_maske) * simdi[:, :, kanal_no]

    return sonuc.astype(np.uint8)

def piksel(nokta):
    return np.array([nokta.x * w, nokta.y * h])

def aci_hesapla(a, b):
    c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    c = np.clip(c, -1, 1)
    return np.degrees(np.arccos(c))

def el_acisi(el):
    bas_ok = piksel(el[4]) - piksel(el[2])
    isaret_ok = piksel(el[8]) - piksel(el[5])
    return aci_hesapla(bas_ok, isaret_ok)

def kadraj_mi(eller):
    if len(eller) != 2:
        return False
    aci1 = el_acisi(eller[0])
    aci2 = el_acisi(eller[1])
    l_tamam = (60 <= aci1 <= 120) and (60 <= aci2 <= 120)

    kose1 = piksel(eller[0][5])
    kose2 = piksel(eller[1][5])
    dx = abs(kose1[0] - kose2[0])
    dy = abs(kose1[1] - kose2[1])
    uzak = dx > w * 0.25 and dy > h * 0.15

    return l_tamam and uzak

TUTMA_SURESI = 3.0
DONMA_SURESI = 2.0
durum = "CANLI"
sayim_baslangic = 0
donma_baslangic = 0
dondurulan = None

FOTO_BOYU = 300
KENAR = 15
ALT_KENAR = 70
KART_RENGI = (235, 240, 242)
YAZI_RENGI = (60, 60, 60)
polaroid = None

def polaroid_yap(kare):
    kh, kw = kare.shape[:2]
    bas = (w - h) // 2
    kesit = kare[:, bas : bas + h]
    foto = cv2.resize(kesit, (FOTO_BOYU, FOTO_BOYU))

    kart = cv2.copyMakeBorder(foto, KENAR, ALT_KENAR, KENAR, KENAR, cv2.BORDER_CONSTANT, value=KART_RENGI)
    tarih = datetime.now().strftime("%d.%m.%Y %H:%M")
    font = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX
    (tw, th), _ = cv2.getTextSize(tarih, font, 0.9, 2)
    x = (kart.shape[1] - tw) // 2
    y = (kart.shape[0] - ALT_KENAR // 2 + th // 2)
    cv2.putText(kart, tarih, (x, y), font, 0.9, YAZI_RENGI, 2, cv2.LINE_AA)
    return kart

klasor_adi = "polaroidler"
os.makedirs(klasor_adi, exist_ok=True)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    zaman_ms = int(time.perf_counter()*1000)
    result = segmenter.segment_for_video(mp_image, zaman_ms) #480 640 1
    maske = result.confidence_masks[0].numpy_view()
    
    tampon.append(frame.copy())
    maske_tampon.append(maske.copy())

    glitch = frame.copy()
    if len(tampon) >= TAMPON_BOYU:
        b = hayalet_kanal(GECIKME_B, 0)
        g = hayalet_kanal(GECIKME_G, 1)
        r = hayalet_kanal(GECIKME_R, 2)
        glitch = cv2.merge([b, g, r])

    el_sonuc = detector.detect_for_video(mp_image, zaman_ms)

    goster = glitch.copy()
    h, w = goster.shape[:2]

    if DEBUG:
        for el, taraf in zip(el_sonuc.hand_landmarks, el_sonuc.handedness):
            for i, nokta in enumerate(el):
                px = int(nokta.x * w)
                py = int(nokta.y * h)
                if i == 4 or i == 8:
                    cv2.circle(goster, (px, py), 3, (0, 0, 255), -1)
                else:
                    cv2.circle(goster, (px, py), 3, (0, 255, 0), -1)

            etiket = taraf[0].category_name
            bilek = el[0]
            cv2.putText(goster, etiket, (int(bilek.x*w), int(bilek.y*h) + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    kadraj = kadraj_mi(el_sonuc.hand_landmarks)
    if kadraj:
        cv2.putText(goster, "KADRAJ",(50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    simdi = time.perf_counter()

    if durum == "CANLI":
        if kadraj:
            durum = "SAYIM"
            sayim_baslangic = simdi
    elif durum == "SAYIM":
        gecen_zaman = simdi - sayim_baslangic
        if not kadraj:
            durum = "CANLI"
        elif gecen_zaman >= TUTMA_SURESI:
            durum = "DONDUR"
            dondurulan = glitch.copy()
            polaroid = polaroid_yap(dondurulan)
            dosya_adi = datetime.now().strftime("polaroid_%Y%m%d_%H%M%S.png")
            yol = os.path.join(klasor_adi, dosya_adi)
            basarili = cv2.imwrite(yol, polaroid)
            print("Kaydedildi:" if basarili else "Kaydedilemedi.", yol)
            donma_baslangic = simdi
    elif durum == "DONDUR":
        if simdi - donma_baslangic >= DONMA_SURESI:
            durum = "CANLI"

    if durum == "DONDUR":
        goster = glitch.copy()
    else:
        goster = glitch.copy()
    if durum == "SAYIM":
        kalan = math.ceil(TUTMA_SURESI - (simdi - sayim_baslangic))
        cv2.putText(goster, str(kalan), (w // 2 - 30, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 6)
    if DEBUG:
        cv2.putText(goster, durum, (10,30), cv2.FONT_HERSHEY_COMPLEX, 0.7, (255, 255, 255), 2)
    if durum == "DONDUR" and polaroid is not None:
        t = simdi - donma_baslangic
        ph, pw = polaroid.shape[:2]
        x = (w - pw) // 2
        y = (h - ph) // 2 + int(8 * math.sin(2 * math.pi * 0.5 * t))
        y = max(0, min(y, h - ph))
        alfa = min(1.0, t/0.5)
        bolge = goster[ y : y + ph, x : x + pw]
        karisim = cv2.addWeighted(polaroid, alfa, bolge, 1 - alfa, 0)
        goster[y : y + ph, x : x + pw] = karisim

    cv2.imshow("cam", goster)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

detector.close()
segmenter.close()
cap.release()
cv2.destroyAllWindows()


