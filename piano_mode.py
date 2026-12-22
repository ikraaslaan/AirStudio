"""
piano_mode.py - Sanal Piyano Enstrüman Modülü
---------------------------------------------
8 beyaz (DO - DO') ve 5 siyah (diyez) tuştan oluşan 1 oktavlık 3B piyano sahnesini yönetir.
Temel mekanikler:
- Öncelikli dikdörtgen çakışma kontrolü (önce üstteki siyah tuşlar, sonra beyaz tuşlar).
- 4 parmak (İşaret, Orta, Yüzük, Serçe) bağımsız basma algılama (akor basma desteği)
  ve klavyeden 'F' tuşuyla tek parmak dokunmatik moda geçiş imkânı.
- Durum kilidi (Debouncing): Parmak tuşun içinde kaldığı sürece nota tekrar çalmaz.
"""

import os
import time
import cv2
import numpy as np
from background_engine import BackgroundEngine
from ui_helper import draw_camera_circle, draw_rounded_panel, draw_text_tr, open_camera


class PianoMode:
    """
    3B Stüdyo Kuyruklu Piyano Modülü.
    Çizim sırası:
    1. Arka Plan & 3B Piyano Sahnesi (assets/images/piano_stage.png)
    2. Basılı/Gezinilen Tuş Parlamaları, Nota Etiketleri ve Üst Kenar Işıması
    3. Tuşların Üzerinde Sıcak Altın Holografik Stüdyo Elleri & 4 Parmak İmleci
    4. Modern HUD Paneli ve Sağ Üst Yuvarlak El Takibi Dairesi
    """

    STAGE_IMAGE_PATH = os.path.join("assets", "images", "piano_stage.png")

    # 3B piyano görselindeki 8 Beyaz Tuşun normalize yatay (x1_oran, x2_oran) sınırları
    WHITE_KEY_ZONES = [
        ("C4", "DO",  "262 Hz", 0.1359, 0.2227),
        ("D4", "RE",  "294 Hz", 0.2281, 0.3148),
        ("E4", "Mİ",  "330 Hz", 0.3195, 0.4062),
        ("F4", "FA",  "349 Hz", 0.4117, 0.4984),
        ("G4", "SOL", "392 Hz", 0.5031, 0.5906),
        ("A4", "LA",  "440 Hz", 0.5953, 0.6828),
        ("B4", "Sİ",  "494 Hz", 0.6875, 0.7758),
        ("C5", "DO'", "523 Hz", 0.7797, 0.8664),
    ]

    # 3B piyano görselindeki 5 Siyah Tuşun (2+3 klasik piyano düzeni) normalize yatay sınırları
    BLACK_KEY_ZONES = [
        ("C#4", "C#", 0.2070, 0.2500),
        ("D#4", "D#", 0.3078, 0.3508),
        ("F#4", "F#", 0.4836, 0.5266),
        ("G#4", "G#", 0.5828, 0.6258),
        ("A#4", "A#", 0.6820, 0.7250),
    ]

    # Tuşların ekrandaki dikey başlangıç ve bitiş oranları (siyah tuşlar daha kısadır)
    KEY_Y1_RATIO = 0.3875
    WHITE_Y2_RATIO = 0.8250
    BLACK_Y2_RATIO = 0.6736

    # Piyano sahnesini ekranı dolu dolu kaplayacak, aynı zamanda sağdaki
    # kamera dairesi ve MODLAR menüsüne hiç değmeyecek biçimde konumlandır
    STAGE_SCALE_X = 0.90
    STAGE_SCALE_Y = 1.08
    STAGE_OX_RATIO = 0.018
    STAGE_OY_RATIO = -0.082

    # Çoklu parmak modunda takip edilen 4 parmak: (Adı, Parmak Ucu TIP #, Orta Eklem PIP #)
    PLAY_FINGERS = [
        ("Isaret", 8, 6),
        ("Orta",   12, 10),
        ("Yuzuk",  16, 14),
        ("Serce",  20, 18),
    ]

    # Tuşların üzerine çizilecek holografik el iskeleti kemik bağlantıları
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
    ]

    def __init__(self, sound_engine, bg_engine: BackgroundEngine | None = None):
        self.sound_engine = sound_engine
        self.bg_engine = bg_engine if bg_engine is not None else BackgroundEngine()
        # Varsayılan: 4 Parmak (Açık elde gezinir, parmak aşağı inince/bükülünce basar)
        self.multi_finger_mode = True
        # Her parmağın o an kilitli olduğu notayı tutar (Debouncing): {"Right_Isaret": "C4"}
        self.active_keys = {}
        # Histerezis koruması için her parmağın önceki karedeki basılı/serbest durumu
        self.finger_pressed_state = {}
        # Kısa süreli altın nota ışıması için her notanın son çalınma zamanı
        self.key_flash_time = {}
        self.last_played = "Nota bekleniyor..."
        self._stage_cache = {}  # Farklı ekran boyutları için ölçekli görsel önbelleği
        self._stage_raw = self._load_stage_image()

    def _load_stage_image(self) -> np.ndarray | None:
        """3B piyano sahnesini diskten yükler (np.fromfile Türkçe klasör yollarıyla uyumludur)."""
        if os.path.exists(self.STAGE_IMAGE_PATH):
            data = np.fromfile(self.STAGE_IMAGE_PATH, dtype=np.uint8)
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        return None

    def _get_stage_rect(self, w: int, h: int) -> tuple[int, int, int, int]:
        """Piyano sahnesinin ekrandaki (ox, oy, sw, sh) dikdörtgen yerleşimini döndürür."""
        sw = int(w * self.STAGE_SCALE_X)
        sh = int(h * self.STAGE_SCALE_Y)
        ox = int(w * self.STAGE_OX_RATIO)
        oy = int(h * self.STAGE_OY_RATIO)
        return ox, oy, sw, sh

    def _get_stage_canvas(self, w: int, h: int) -> np.ndarray | None:
        """
        Piyano görselini ilk çağrıda ekranı dolu dolu kaplayacak biçimde yerleştirip
        önbellekte saklar; sağdaki menü ve alt çubukla temiz boşluk bırakır.
        """
        if self._stage_raw is None:
            return None
        key = (w, h)
        if key not in self._stage_cache:
            ox, oy, sw, sh = self._get_stage_rect(w, h)

            # Kenar rengini görselin köşesinden alarak dikişsiz stüdyo fonu oluştur
            bg_col = self._stage_raw[2, 2].tolist()
            canvas = np.full((h, w, 3), bg_col, dtype=np.uint8)
            resized = cv2.resize(self._stage_raw, (sw, sh), interpolation=cv2.INTER_AREA)

            # Güvenli kırpma ile piyanoyu tuvale yerleştir
            y1, y2 = max(0, oy), min(h, oy + sh)
            x1, x2 = max(0, ox), min(w, ox + sw)
            canvas[y1:y2, x1:x2] = resized[y1 - oy : y2 - oy, x1 - ox : x2 - ox]
            self._stage_cache[key] = canvas
        return self._stage_cache[key]

    def toggle_finger_mode(self) -> str:
        """'F' tuşuyla 4 Parmak (basarak/akor) ile Tek Parmak (dokunmatik) arasında geçiş yapar."""
        self.multi_finger_mode = not self.multi_finger_mode
        self.reset()
        return self.finger_mode_label

    @property
    def finger_mode_label(self) -> str:
        """HUD üzerinde gösterilecek aktif parmak modu etiketi."""
        return "4 Parmak (Basarak)" if self.multi_finger_mode else "Tek Parmak (Dokun)"

    def reset(self):
        """Mod geçişlerinde tüm tuş kilitlerini ve basım durumlarını temizler."""
        self.active_keys.clear()
        self.finger_pressed_state.clear()
        self.key_flash_time.clear()

    def _get_layout(self, w: int, h: int) -> tuple[list[dict], list[dict]]:
        """Oransal tuş tanımlarını ölçeklenmiş piyano sahnesinin birebir piksel sınırlarına çevirir."""
        ox, oy, sw, sh = self._get_stage_rect(w, h)

        y1 = oy + int(self.KEY_Y1_RATIO * sh)
        wy2 = oy + int(self.WHITE_Y2_RATIO * sh)
        by2 = oy + int(self.BLACK_Y2_RATIO * sh)

        white_keys = [
            {
                "note": note,
                "label": label,
                "freq": freq,
                "x1": ox + int(rx1 * sw),
                "y1": y1,
                "x2": ox + int(rx2 * sw),
                "y2": wy2,
            }
            for note, label, freq, rx1, rx2 in self.WHITE_KEY_ZONES
        ]

        black_keys = [
            {
                "note": note,
                "label": label,
                "freq": "",
                "x1": ox + int(rx1 * sw),
                "y1": y1,
                "x2": ox + int(rx2 * sw),
                "y2": by2,
            }
            for note, label, rx1, rx2 in self.BLACK_KEY_ZONES
        ]
        return white_keys, black_keys

    def _find_key_at(self, x: int, y: int, white_keys: list[dict], black_keys: list[dict]) -> dict | None:
        """
        Dikdörtgen Çakışma Tespiti (Collision Detection):
        Siyah tuşlar beyaz tuşların üst yarısının üzerinde durduğu için ÖNCE siyah tuşlar
        kontrol edilir; siyah tuşta değilse beyaz tuşlara bakılır.
        """
        for bk in black_keys:
            if bk["x1"] <= x <= bk["x2"] and bk["y1"] <= y <= bk["y2"]:
                return bk
        for wk in white_keys:
            if wk["x1"] <= x <= wk["x2"] and wk["y1"] <= y <= wk["y2"]:
                return wk
        return None

    def _draw_key_overlays(
        self,
        frame: np.ndarray,
        white_keys: list[dict],
        black_keys: list[dict],
        pressed_notes: set,
        hovered_notes: set,
        now: float,
    ):
        """Basılan/gezinilen tuşlara Sıcak Altın vurgu, nota isimleri ve üst kenar ışıması çizer."""
        # 1. Beyaz tuşların yarı saydam basım/gezinme vurgusu (aktif tuş yoksa kopya alma)
        if pressed_notes or hovered_notes:
            overlay = frame.copy()
            has_overlay = False
            for wk in white_keys:
                note = wk["note"]
                if note in pressed_notes:
                    cv2.rectangle(overlay, (wk["x1"] + 2, wk["y1"] + 2), (wk["x2"] - 2, wk["y2"] - 2), (95, 195, 245), -1)
                    has_overlay = True
                elif note in hovered_notes:
                    cv2.rectangle(overlay, (wk["x1"] + 2, wk["y1"] + 2), (wk["x2"] - 2, wk["y2"] - 2), (160, 215, 245), -1)
                    has_overlay = True

            if has_overlay:
                cv2.addWeighted(overlay, 0.38, frame, 0.62, 0, frame)

            # 2. Siyah tuşlar beyaz tuşların üstünde olduğundan ayrı katmanda vurgulanır
            b_overlay = frame.copy()
            has_b = False
            for bk in black_keys:
                note = bk["note"]
                if note in pressed_notes:
                    cv2.rectangle(b_overlay, (bk["x1"], bk["y1"]), (bk["x2"], bk["y2"]), (95, 195, 245), -1)
                    has_b = True
                elif note in hovered_notes:
                    cv2.rectangle(b_overlay, (bk["x1"], bk["y1"]), (bk["x2"], bk["y2"]), (130, 185, 225), -1)
                    has_b = True

            if has_b:
                cv2.addWeighted(b_overlay, 0.55, frame, 0.45, 0, frame)

        # 3. Tuş kenarlıkları ve Türkçe Segoe UI nota/frekans etiketleri
        for wk in white_keys:
            cx = (wk["x1"] + wk["x2"]) // 2
            if wk["note"] in pressed_notes:
                cv2.rectangle(frame, (wk["x1"] + 1, wk["y1"] + 1), (wk["x2"] - 1, wk["y2"] - 1), (95, 205, 255), 2)
            draw_text_tr(frame, wk["label"], cx, wk["y2"] - 42, size=18, color=(32, 34, 42), bold=True, align="center")
            draw_text_tr(frame, wk["freq"], cx, wk["y2"] - 20, size=11, color=(95, 98, 108), bold=False, align="center")

        for bk in black_keys:
            cx = (bk["x1"] + bk["x2"]) // 2
            is_p = bk["note"] in pressed_notes
            if is_p:
                cv2.rectangle(frame, (bk["x1"], bk["y1"]), (bk["x2"], bk["y2"]), (110, 215, 255), 2)
            txt_c = (20, 22, 28) if is_p else (200, 205, 218)
            draw_text_tr(frame, bk["label"], cx, bk["y2"] - 22, size=12, color=txt_c, bold=True, align="center")

        # 4. Tek geçişli toplamsal (additive) Sıcak Altın nota ışıması (0.28 sn sürer)
        if self.key_flash_time:
            fx_layer = np.zeros_like(frame)
            has_fx = False
            for k in black_keys + white_keys:
                hit_t = self.key_flash_time.get(k["note"], -1.0)
                elapsed = now - hit_t
                if 0.0 <= elapsed < 0.28:
                    fade = 1.0 - (elapsed / 0.28)
                    cx = (k["x1"] + k["x2"]) // 2
                    gy = k["y1"] - 6
                    r = int(28 * (1.25 - 0.35 * fade))
                    cv2.circle(fx_layer, (cx, gy), r, tuple(int(c * fade * 0.85) for c in (95, 195, 245)), -1, cv2.LINE_AA)
                    has_fx = True

            if has_fx:
                cv2.add(frame, fx_layer, dst=frame)
            else:
                self.key_flash_time.clear()

    def _draw_studio_hands(self, frame: np.ndarray, fingers: list[dict], active_tips: list[dict]):
        """Tuşların üzerinde yarı saydam Sıcak Altın holografik elleri ve parmak ucu imleçlerini çizer."""
        h, w, _ = frame.shape

        # 1. Yarı saydam 21 eklemli Sıcak Altın el iskeleti
        hand_overlay = frame.copy()
        has_hand = False
        for finger in fingers:
            lms = finger.get("landmarks")
            if not lms:
                continue
            has_hand = True
            pts = [(int(nx * w), int(ny * h)) for nx, ny in lms]
            for i, j in self.HAND_CONNECTIONS:
                cv2.line(hand_overlay, pts[i], pts[j], (75, 155, 210), 5, cv2.LINE_AA)
                cv2.line(hand_overlay, pts[i], pts[j], (130, 210, 250), 2, cv2.LINE_AA)
            for px, py in pts:
                cv2.circle(hand_overlay, (px, py), 4, (170, 225, 255), -1, cv2.LINE_AA)

        if has_hand:
            cv2.addWeighted(hand_overlay, 0.58, frame, 0.42, 0, frame)

        # 2. Parmak ucu imleçleri: gezinirken ince halka, tuşa basılıyken parlak dolu altın küre
        for tip in active_tips:
            tx, ty = tip["x"], tip["y"]
            if tip["pressed"]:
                cv2.circle(frame, (tx, ty), 18, (95, 195, 245), 2, cv2.LINE_AA)
                cv2.circle(frame, (tx, ty), 10, (105, 205, 252), -1, cv2.LINE_AA)
                cv2.circle(frame, (tx, ty), 4, (255, 255, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(frame, (tx, ty), 12, (115, 200, 245), 2, cv2.LINE_AA)
                cv2.circle(frame, (tx, ty), 3, (235, 242, 255), -1, cv2.LINE_AA)

    def update_and_draw(
        self,
        frame: np.ndarray,
        fingers: list[dict],
        cam_preview: np.ndarray | None = None,
    ):
        """
        Her karede çakışma, 4 parmak basma kontrolü, durum kilidi (Debouncing),
        ses çalma ve tüm 3B piyano katmanlarının çizimini gerçekleştirir.
        """
        h, w, _ = frame.shape
        now = time.perf_counter()
        white_keys, black_keys = self._get_layout(w, h)

        pressed_notes = set()
        hovered_notes = set()
        active_tips = []
        current_tip_ids = set()

        # Her elin aktif parmaklarını (4 parmak veya tek parmak) ayrı ayrı değerlendir
        for finger in fingers:
            hand_id = finger["hand"]
            lms = finger.get("landmarks")

            if self.multi_finger_mode and lms:
                # Kameraya yakın/uzak mesafeden etkilenmemek için avuç büyüklüğünü referans al
                palm_size = max(0.05, float(np.hypot(lms[9][0] - lms[0][0], lms[9][1] - lms[0][1])))
                finger_defs = self.PLAY_FINGERS
            else:
                palm_size = 0.20
                finger_defs = [("Isaret", 8, 6)]

            for fname, tip_idx, pip_idx in finger_defs:
                tip_id = f"{hand_id}_{fname}"
                current_tip_ids.add(tip_id)

                if lms:
                    tx = int(lms[tip_idx][0] * w)
                    ty = int(lms[tip_idx][1] * h)
                    tip_ny = lms[tip_idx][1]
                    pip_ny = lms[pip_idx][1]
                else:
                    tx, ty = finger["x"], finger["y"]
                    tip_ny, pip_ny = 0.5, 0.5

                # 4 Parmak Modu: Parmak ucunun orta ekleme (PIP) göre yüksekliğine bakılır.
                # Histerezis (0.10 basma / 0.22 bırakma) sınırda titremeyi önler.
                if self.multi_finger_mode and lms:
                    was_pressed = self.finger_pressed_state.get(tip_id, False)
                    lift_ratio = (pip_ny - tip_ny) / palm_size
                    if was_pressed:
                        is_pressed = lift_ratio < 0.22  # Parmağı hafif kaldırınca serbest kalır
                    else:
                        is_pressed = lift_ratio < 0.10  # Parmağı aşağı indirince basılı sayılır
                    self.finger_pressed_state[tip_id] = is_pressed
                else:
                    # Tek parmak dokunmatik modda tuş alanına girmek basmak için yeterlidir
                    is_pressed = True

                hit_key = self._find_key_at(tx, ty, white_keys, black_keys)
                active_tips.append({"x": tx, "y": ty, "pressed": is_pressed and (hit_key is not None)})

                if hit_key is not None:
                    note = hit_key["note"]
                    if is_pressed:
                        pressed_notes.add(note)
                        prev_note = self.active_keys.get(tip_id)
                        # DURUM KİLİDİ (Debouncing): Yalnızca yeni tuşa basıldığında 1 kez ses çal
                        if note != prev_note:
                            self.sound_engine.play_piano(note)
                            self.key_flash_time[note] = now
                            freq_info = f"  •  {hit_key['freq']}" if hit_key["freq"] else ""
                            self.last_played = f"{hit_key['label']} [{note}]{freq_info}"
                        self.active_keys[tip_id] = note
                    else:
                        hovered_notes.add(note)
                        self.active_keys[tip_id] = None
                else:
                    self.active_keys[tip_id] = None

        # Kameradan çıkan parmakların kilitlerini temizle
        for tid in list(self.active_keys.keys()):
            if tid not in current_tip_ids:
                del self.active_keys[tid]
                self.finger_pressed_state.pop(tid, None)

        # KATMAN 1: ARKA PLAN + 3B KUYRUKLU PİYANO SAHNESİ
        stage_bg = self._get_stage_canvas(w, h)
        if stage_bg is not None:
            if self.bg_engine.current_mode == BackgroundEngine.MODE_DARK_STUDIO:
                frame[:] = stage_bg
            else:
                # Dark Overlay AR: %65 karartılmış canlı kamera + yarı saydam 3B piyano
                self.bg_engine.apply(frame)
                cv2.addWeighted(stage_bg, 0.72, frame, 0.45, 0, frame)
        else:
            self.bg_engine.apply(frame)

        # KATMAN 2: TUŞ VURGULARI, NOTA ETİKETLERİ VE ÜST IŞIMA
        self._draw_key_overlays(frame, white_keys, black_keys, pressed_notes, hovered_notes, now)

        # KATMAN 3: SICAK ALTIN HOLOGRAFİK ELLER VE PARMAK İMLEÇLERİ
        self._draw_studio_hands(frame, fingers, active_tips)

        # KATMAN 4: SAĞ ÜST YUVARLAK KAMERA ÖNİZLEMESİ VE ALT BİLGİ ÇUBUĞU
        if cam_preview is not None:
            has_hand = len(fingers) > 0
            ring_color = (95, 195, 245) if has_hand else (95, 105, 125)
            circle_cx, circle_cy, circle_r = w - 88, 86, 62
            draw_camera_circle(
                frame,
                cam_preview,
                cx=circle_cx,
                cy=circle_cy,
                radius=circle_r,
                ring_color=ring_color,
                fingers=fingers,
            )
            status_lbl = "El Algılandı" if has_hand else "El Bekleniyor"
            draw_text_tr(frame, status_lbl, circle_cx, circle_cy + circle_r + 16, size=12, color=ring_color, bold=True, align="center")

        # Alt bilgi çubuğu (son çalınan nota ve anlık basılı notalar)
        bar_h = 48
        by1, by2 = h - bar_h - 14, h - 14
        bx1, bx2 = int(w * 0.14), int(w * 0.86)
        draw_rounded_panel(frame, bx1, by1, bx2, by2, radius=18, fill_color=(16, 18, 26), alpha=0.84)

        mid_y = (by1 + by2) // 2
        draw_text_tr(frame, f"Çalınan Nota: {self.last_played}", bx1 + 22, mid_y, size=15, color=(240, 244, 252), bold=True)

        active_notes = sorted(pressed_notes)
        status_txt = f"Basılı: {', '.join(active_notes)}" if active_notes else "Gezinmek için açık el  •  Çalmak için parmağı indir"
        draw_text_tr(frame, status_txt, bx2 - 22, mid_y, size=12, color=(175, 190, 210), bold=False, align="right")


if __name__ == "__main__":
    # Bu dosya tek başına çalıştırıldığında yalnızca Piyano modunu test eder
    from hand_tracker import HandTracker
    from sound_engine import SoundEngine

    print("Piyano Modu (3B Stüdyo + 4 Parmak) başlatılıyor... [F]: Parmak Modu | [B]: Arka Plan | [Q]: Çıkış")
    cap = open_camera(1280, 720)
    tracker = HandTracker()
    sound = SoundEngine()
    bg = BackgroundEngine(overlay_darkness=0.65)
    piano = PianoMode(sound, bg_engine=bg)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        cam_preview = frame.copy()
        fingers = tracker.process_frame(frame, draw_landmarks=False)
        piano.update_and_draw(frame, fingers, cam_preview=cam_preview)

        cv2.imshow("Air Studio - Piyano Modu (F: Parmak Modu | B: Arka Plan | Q: Cikis)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key in (ord("b"), ord("B")):
            print(f"Arka plan değiştirildi -> {bg.toggle_mode()}")
        elif key in (ord("f"), ord("F")):
            print(f"Parmak modu değiştirildi -> {piano.toggle_finger_mode()}")

    cap.release()
    cv2.destroyAllWindows()
