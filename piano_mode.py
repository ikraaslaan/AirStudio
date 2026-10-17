import cv2
import numpy as np


class PianoMode:
    """
    Sanal Piyano Modülü.
    - 8 Beyaz Tuş (DO - DO') ve üst aralarında 5 Siyah Tuş (C#, D#, F#, G#, A#) içerir.
    - Parmak ucu koordinatları ile tuş alanlarının çakışmasını (Collision Detection) kontrol eder.
    - Durum kilidi (Debouncing) ile parmak tuş içindeyken sesin tekrar etmesini engeller.
    - Alt kısımda canlı durum paneli (HUD) ile basılan notayı ve parmak verilerini gösterir.
    """

    WHITE_KEYS = [
        ("C4", "DO", "262 Hz"),
        ("D4", "RE", "294 Hz"),
        ("E4", "MI", "330 Hz"),
        ("F4", "FA", "349 Hz"),
        ("G4", "SOL", "392 Hz"),
        ("A4", "LA", "440 Hz"),
        ("B4", "SI", "494 Hz"),
        ("C5", "DO'", "523 Hz"),
    ]

    # Siyah tuşlar: (Nota kodu, Etiket, Solundaki beyaz tuşun indeksi)
    BLACK_KEYS = [
        ("C#4", "C#", 0),
        ("D#4", "D#", 1),
        ("F#4", "F#", 3),
        ("G#4", "G#", 4),
        ("A#4", "A#", 5),
    ]

    def __init__(self, sound_engine):
        self.sound_engine = sound_engine
        self.active_keys = {}  # {"Right": "C4", "Left": None}
        self.last_played = "Henuz nota calinmadi"

    def _get_layout(self, frame_w: int, frame_h: int) -> tuple[list[dict], list[dict]]:
        """Beyaz ve siyah tuşların ekrandaki dikdörtgen koordinatlarını hesaplar."""
        num_white = len(self.WHITE_KEYS)
        margin_x = int(frame_w * 0.06)
        usable_w = frame_w - 2 * margin_x
        gap = 6
        white_w = (usable_w - gap * (num_white - 1)) // num_white

        white_y1 = int(frame_h * 0.14)
        white_y2 = int(frame_h * 0.62)

        white_rects = []
        for i, (note, label, freq_str) in enumerate(self.WHITE_KEYS):
            x1 = margin_x + i * (white_w + gap)
            x2 = x1 + white_w
            white_rects.append(
                {
                    "note": note,
                    "label": label,
                    "freq": freq_str,
                    "x1": x1,
                    "y1": white_y1,
                    "x2": x2,
                    "y2": white_y2,
                }
            )

        # Siyah tuşlar beyaz tuşların üst yarısında ve iki beyaz tuşun ortasında yer alır
        black_w = int(white_w * 0.60)
        black_y1 = white_y1
        black_y2 = white_y1 + int((white_y2 - white_y1) * 0.56)

        black_rects = []
        for note, label, left_idx in self.BLACK_KEYS:
            center_x = white_rects[left_idx]["x2"] + gap // 2
            x1 = center_x - black_w // 2
            x2 = center_x + black_w // 2
            black_rects.append(
                {
                    "note": note,
                    "label": label,
                    "freq": "",
                    "x1": x1,
                    "y1": black_y1,
                    "x2": x2,
                    "y2": black_y2,
                }
            )

        return white_rects, black_rects

    def update_and_draw(self, frame: np.ndarray, fingers: list[dict]):
        """Çakışma kontrolü, ses tetikleme ve tam ekran piyano + alt HUD çizimi."""
        h, w, _ = frame.shape
        white_keys, black_keys = self._get_layout(w, h)

        pressed_notes = set()
        current_hands = set()

        # 1. Collision Detection (Önce üstteki Siyah Tuşlar, sonra Beyaz Tuşlar) & Debouncing
        for finger in fingers:
            hand_id = finger["hand"]
            fx, fy = finger["x"], finger["y"]
            current_hands.add(hand_id)

            hit_key = None
            for bk in black_keys:
                if bk["x1"] <= fx <= bk["x2"] and bk["y1"] <= fy <= bk["y2"]:
                    hit_key = bk
                    break

            if hit_key is None:
                for wk in white_keys:
                    if wk["x1"] <= fx <= wk["x2"] and wk["y1"] <= fy <= wk["y2"]:
                        hit_key = wk
                        break

            hit_note = hit_key["note"] if hit_key else None
            prev_note = self.active_keys.get(hand_id)

            if hit_note is not None:
                pressed_notes.add(hit_note)
                if hit_note != prev_note:
                    self.sound_engine.play_piano(hit_note)
                    freq_info = f" ({hit_key['freq']})" if hit_key["freq"] else ""
                    self.last_played = f"{hit_key['label']} [{hit_note}]{freq_info}"

            self.active_keys[hand_id] = hit_note

        for hand_id in list(self.active_keys.keys()):
            if hand_id not in current_hands:
                del self.active_keys[hand_id]

        # 2. Yarı Saydam Klavye ve Alt/Üst Panelleri Çizme
        overlay = frame.copy()

        # Üst Başlık Barı
        cv2.rectangle(overlay, (0, 0), (w, int(h * 0.10)), (25, 25, 35), -1)

        # Beyaz Tuşlar
        for wk in white_keys:
            is_pressed = wk["note"] in pressed_notes
            color = (90, 235, 130) if is_pressed else (245, 245, 250)
            cv2.rectangle(overlay, (wk["x1"], wk["y1"]), (wk["x2"], wk["y2"]), color, -1)

        # Siyah Tuşlar
        for bk in black_keys:
            is_pressed = bk["note"] in pressed_notes
            color = (0, 200, 255) if is_pressed else (35, 35, 45)
            cv2.rectangle(overlay, (bk["x1"], bk["y1"]), (bk["x2"], bk["y2"]), color, -1)

        # Alt Bilgi Paneli (HUD)
        hud_y1 = int(h * 0.84)
        cv2.rectangle(overlay, (int(w * 0.06), hud_y1), (int(w * 0.94), h - 20), (25, 25, 35), -1)

        # Yarı saydamlık uygula
        cv2.addWeighted(overlay, 0.62, frame, 0.38, 0, frame)

        # 3. Kenarlıklar ve Metinler
        cv2.putText(
            frame,
            "AIR STUDIO  |  PIANO MODE",
            (int(w * 0.06), int(h * 0.065)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )

        # Beyaz Tuş Çerçeveleri ve İsimleri
        for wk in white_keys:
            is_pressed = wk["note"] in pressed_notes
            border_color = (0, 255, 100) if is_pressed else (70, 70, 80)
            cv2.rectangle(
                frame, (wk["x1"], wk["y1"]), (wk["x2"], wk["y2"]), border_color, 3 if is_pressed else 2
            )
            tx = wk["x1"] + (wk["x2"] - wk["x1"]) // 2 - 22
            cv2.putText(
                frame, wk["label"], (tx, wk["y2"] - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (25, 25, 25), 2
            )
            cv2.putText(
                frame, wk["freq"], (tx - 8, wk["y2"] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1
            )

        # Siyah Tuş Çerçeveleri ve İsimleri
        for bk in black_keys:
            is_pressed = bk["note"] in pressed_notes
            border_color = (0, 230, 255) if is_pressed else (15, 15, 20)
            cv2.rectangle(
                frame, (bk["x1"], bk["y1"]), (bk["x2"], bk["y2"]), border_color, 2
            )
            tx = bk["x1"] + (bk["x2"] - bk["x1"]) // 2 - 16
            cv2.putText(
                frame, bk["label"], (tx, bk["y2"] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 2
            )

        # Alt HUD Çerçevesi ve Canlı Bilgiler
        cv2.rectangle(frame, (int(w * 0.06), hud_y1), (int(w * 0.94), h - 20), (100, 200, 255), 2)
        cv2.putText(
            frame,
            f"Calinan Nota: {self.last_played}",
            (int(w * 0.08), hud_y1 + 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (100, 255, 180),
            2,
        )

        lock_status = ", ".join([f"{k}:{v}" for k, v in self.active_keys.items() if v]) or "Serbest"
        cv2.putText(
            frame,
            f"Durum Kilidi (Debouncing): {lock_status}",
            (int(w * 0.08), hud_y1 + 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (220, 220, 220),
            2,
        )


if __name__ == "__main__":
    from hand_tracker import HandTracker
    from sound_engine import SoundEngine

    print("Piyano Modu testi başlatılıyor... Çıkmak için 'q' tuşuna basın.")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    tracker = HandTracker()
    sound = SoundEngine()
    piano = PianoMode(sound)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        fingers = tracker.process_frame(frame, draw_landmarks=True)
        piano.update_and_draw(frame, fingers)

        cv2.imshow("Air Studio - Piyano Modu Testi (Cikis: Q)", frame)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
