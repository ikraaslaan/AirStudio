import os
import time
import urllib.request
from collections import deque
import cv2
import mediapipe as mp
import numpy as np


class HandTracker:
    """
    MediaPipe Hands ile el takibi yapar (Hem MediaPipe 0.10.x hem de 1.x / Python 3.13 uyumlu).
    - 21 eklem noktasından işaret parmağı ucunu (Landmark #8) takip eder.
    - Hareketli Ortalama Filtresi (Moving Average) ile kamera titremesini yumuşatır.
    - Sayısal türev ile dikey vuruş hızını (v_y = dy / dt) hesaplar.
    """

    WRIST = 0                # Bilek eklemi (bükülmeyen kararlı eksen başlangıcı)
    INDEX_FINGER_TIP = 8     # İşaret parmağı ucu (Piyano dokunma noktası)
    PALM_CENTER = 9          # Avuç içi merkezi (Orta parmak MCP eklemi)
    STICK_EXTENSION = 85.0   # Parmak ucundan ileriye doğru kontrollü baget uzatma miktarı (piksel)
    MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )
    # 21 eklem noktasını birleştiren el iskeleti bağlantıları
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),        # Başparmak
        (0, 5), (5, 6), (6, 7), (7, 8),        # İşaret parmağı
        (5, 9), (9, 10), (10, 11), (11, 12),   # Orta parmak
        (9, 13), (13, 14), (14, 15), (15, 16), # Yüzük parmağı
        (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Serçe parmak ve avuç
    ]

    def __init__(self, max_hands: int = 2, window_size: int = 4):
        self.window_size = window_size
        self.history = {
            "Left": deque(maxlen=window_size),
            "Right": deque(maxlen=window_size),
        }
        self.trail_history = {
            "Left": deque(maxlen=8),
            "Right": deque(maxlen=8),
        }
        self.prev_state = {}  # {"Left": (y, timestamp), "Right": (y, timestamp)}

        # MediaPipe sürümüne göre uygun motoru başlat (1.x Tasks API veya 0.10.x Solutions API)
        self.use_tasks_api = not hasattr(mp, "solutions")
        if self.use_tasks_api:
            model_path = self._ensure_model_file()
            base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=max_hands,
                # El sırtı, yan açı ve hızlı darbuka/davul vuruşlarında kopmaması için hassas eşikler
                min_hand_detection_confidence=0.25,
                min_hand_presence_confidence=0.25,
                min_tracking_confidence=0.25,
            )
            self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
            self._start_time = time.perf_counter()
            self._last_ts_ms = 0  # Monotonik artan zaman damgası koruması
        else:
            import ctypes
            import mediapipe.python.solution_base as sb
            buf = ctypes.create_unicode_buffer(512)
            if ctypes.windll.kernel32.GetShortPathNameW(sb.__file__, buf, 512):
                sb.__file__ = buf.value
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=max_hands,
                min_detection_confidence=0.25,
                min_tracking_confidence=0.25,
            )

    def _ensure_model_file(self) -> str:
        """MediaPipe 1.x için gerekli hand_landmarker.task modelini assets/ klasörüne indirir."""
        os.makedirs("assets", exist_ok=True)
        model_path = os.path.join("assets", "hand_landmarker.task")
        if not os.path.exists(model_path):
            print("MediaPipe el modeli indiriliyor (assets/hand_landmarker.task)...")
            urllib.request.urlretrieve(self.MODEL_URL, model_path)
        return model_path

    def _extract_hands(self, rgb_frame: np.ndarray) -> list[tuple[str, list]]:
        """Her el için (label, 21_landmark_listesi) döndürür."""
        extracted = []
        if self.use_tasks_api:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            raw_ts = int((time.perf_counter() - self._start_time) * 1000) + 1
            timestamp_ms = max(self._last_ts_ms + 1, raw_ts)
            self._last_ts_ms = timestamp_ms
            res = self.landmarker.detect_for_video(mp_image, timestamp_ms)
            for landmarks, handedness in zip(res.hand_landmarks, res.handedness):
                extracted.append((handedness[0].category_name, landmarks))
        else:
            res = self.hands.process(rgb_frame)
            if res.multi_hand_landmarks and res.multi_handedness:
                for hand_lms, handedness in zip(res.multi_hand_landmarks, res.multi_handedness):
                    extracted.append((handedness.classification[0].label, hand_lms.landmark))
        return extracted

    def _draw_skeleton(self, frame: np.ndarray, landmarks: list):
        """21 eklem noktasını ve el iskeletini şık, yüksek kontrastlı çizgilerle çizer."""
        h, w, _ = frame.shape
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        for i, j in self.HAND_CONNECTIONS:
            cv2.line(frame, pts[i], pts[j], (235, 210, 90), 2, cv2.LINE_AA)
        for idx, (px, py) in enumerate(pts):
            color = (0, 255, 255) if idx == self.INDEX_FINGER_TIP else (255, 255, 255)
            r = 6 if idx == self.INDEX_FINGER_TIP else 3
            cv2.circle(frame, (px, py), r, color, -1, cv2.LINE_AA)

    def process_frame(self, frame: np.ndarray, draw_landmarks: bool = True) -> list[dict]:
        """
        Görüntüyü işler ve tespit edilen her el için yumuşatılmış işaret parmağı
        koordinatlarını ve dikey hızını döndürür:
        [{"hand": "Right", "x": int, "y": int, "vy": float}, ...]
        """
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hands_data = self._extract_hands(rgb_frame)

        now = time.perf_counter()
        detected_fingers = []
        seen_hands = set()

        for idx, (label, landmarks) in enumerate(hands_data):
            # Aynı el etiketi iki kez gelirse çakışmaması için anahtar oluştur
            hand_key = label if label not in seen_hands else f"{label}_{idx}"
            seen_hands.add(hand_key)

            if draw_landmarks:
                self._draw_skeleton(frame, landmarks)

            # Bilek (Landmark #0), İşaret Parmağı Ucu (Landmark #8) ve Avuç İçi (Landmark #9) ham koordinatları
            wrist = landmarks[self.WRIST]
            tip = landmarks[self.INDEX_FINGER_TIP]
            palm = landmarks[self.PALM_CENTER]
            raw_wx, raw_wy = int(wrist.x * w), int(wrist.y * h)
            raw_x, raw_y = int(tip.x * w), int(tip.y * h)
            raw_px, raw_py = int(palm.x * w), int(palm.y * h)

            # 1. Hareketli Ortalama Filtresi (Moving Average Smoothing)
            buf = self.history.setdefault(hand_key, deque(maxlen=self.window_size))
            buf.append((raw_x, raw_y, raw_px, raw_py, raw_wx, raw_wy))
            smooth_x = int(np.mean([p[0] for p in buf]))
            smooth_y = int(np.mean([p[1] for p in buf]))
            palm_x = int(np.mean([p[2] for p in buf]))
            palm_y = int(np.mean([p[3] for p in buf]))
            wrist_x = int(np.mean([p[4] for p in buf]))
            wrist_y = int(np.mean([p[5] for p in buf]))

            # 2. Vektörel Sanal Baget Hesabı: Bükülmeyen kemik ekseni Bilek (P0) -> Avuç İçi (P9)
            # (Parmak bükülse bile açı sapmaz ve titreme/savrulma yaşanmaz)
            dx = float(palm_x - wrist_x)
            dy = float(palm_y - wrist_y)
            norm = float(np.hypot(dx, dy))
            if norm > 10.0:
                ux, uy = dx / norm, dy / norm
            else:
                ux, uy = 0.0, -1.0

            # Baget ucunu işaret parmağı ucundan ileriye doğru STICK_EXTENSION (85 px) kadar uzat
            stick_x = int(smooth_x + ux * self.STICK_EXTENSION)
            stick_y = int(smooth_y + uy * self.STICK_EXTENSION)

            trail_buf = self.trail_history.setdefault(hand_key, deque(maxlen=8))
            trail_buf.append((stick_x, stick_y))

            # 3. Sayısal Türev ile Dikey Hız Hesabı: v_y = (y_t - y_{t-1}) / dt
            vy = 0.0
            palm_vy = 0.0
            stick_vy = 0.0
            if hand_key in self.prev_state:
                prev_y, prev_palm_y, prev_stick_y, prev_t = self.prev_state[hand_key]
                dt = now - prev_t
                if dt > 1e-4:
                    vy = (smooth_y - prev_y) / dt              # Parmak ucu dikey hızı (px/s)
                    palm_vy = (palm_y - prev_palm_y) / dt      # El/avuç merkezi dikey hızı (px/s)
                    stick_vy = (stick_y - prev_stick_y) / dt   # Baget ucu dikey hızı (px/s)

            self.prev_state[hand_key] = (smooth_y, palm_y, stick_y, now)

            # Parmak ucunu ekranda vurgula
            if draw_landmarks:
                cv2.circle(frame, (smooth_x, smooth_y), 8, (0, 255, 255), -1)
                cv2.circle(frame, (smooth_x, smooth_y), 10, (255, 255, 255), 2)

            detected_fingers.append(
                {
                    "hand": hand_key,
                    "x": smooth_x,
                    "y": smooth_y,
                    "vy": vy,
                    "wrist_x": wrist_x,
                    "wrist_y": wrist_y,
                    "palm_x": palm_x,
                    "palm_y": palm_y,
                    "palm_vy": palm_vy,
                    "stick_x": stick_x,
                    "stick_y": stick_y,
                    "stick_vy": stick_vy,
                    "trail": list(trail_buf),
                    "landmarks": [(lm.x, lm.y) for lm in landmarks],
                }
            )

        # Kameradan çıkan ellerin geçmişini temizle
        for key in list(self.history.keys()):
            if key not in seen_hands:
                self.history[key].clear()
                if key in self.trail_history:
                    self.trail_history[key].clear()
                self.prev_state.pop(key, None)

        return detected_fingers


if __name__ == "__main__":
    print("Kamera açılıyor (1280x720 HD)... Çıkmak için 'q' veya 'ESC' tuşuna basın.")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    tracker = HandTracker()

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # Ayna görüntüsü (kullanıcı dostu etkileşim için)
        frame = cv2.flip(frame, 1)
        fingers = tracker.process_frame(frame, draw_landmarks=True)

        # Tespit edilen parmakların koordinat ve dikey hız (v_y) bilgilerini ekrana yazdır
        for idx, f in enumerate(fingers):
            info = f"{f['hand']} El | X:{f['x']} Y:{f['y']} | v_y: {f['vy']:.0f} px/s"
            cv2.putText(
                frame,
                info,
                (20, 40 + idx * 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

        cv2.imshow("Air Studio - HandTracker Test (Cikis: Q)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
