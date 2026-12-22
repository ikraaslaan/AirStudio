"""
darbuka_mode.py - Sanal Türk Darbukası Enstrüman Modülü
-------------------------------------------------------
Tek bir dairesel 3B işlemeli darbuka üzerinde eşmerkezli bölge analizi (Radial Hit-Zone)
ile 4 özgün ritim tınısı üretir:
- Merkez Bölge (r <= 0.45 * R)      -> DÜM (Derin bas; |v_y| >= 900 px/s için patlayıcı SLAP)
- Sağ Kenar Halkası (r > 0.45 * R)  -> TEK (Keskin sağ kenar vuruşu)
- Sol Kenar Halkası (r > 0.45 * R)  -> KA  (Hızlı sol kenar vuruşu)
Ayrıca yerinde arka arkaya ritim (Tap-in-Place) ve simetrik canlı yan ekolayzer içerir.
"""

import os
import time
import cv2
import numpy as np
from background_engine import BackgroundEngine
from ui_helper import draw_camera_circle, draw_rounded_panel, draw_text_tr, open_camera


class DarbukaMode:
    """
    3B İşlemeli Türk Darbukası Modülü.
    Çizim sırası:
    1. Arka Plan & Temiz 3B Darbuka Sahnesi (assets/images/darbuka_stage.png)
    2. Sol ve Sağ Kanatlarda Vuruşa Tepki Veren Simetrik Sıcak Altın Ekolayzer
    3. Temas Noktasında Tek Geçişli Flash FX ve Ripple Şok Dalgası
    4. Pürüzsüz Sıcak Altın Parmak Ucu İmleçleri
    5. Modern HUD Paneli ve Sağ Üst Yuvarlak El Takibi Dairesi
    """

    STAGE_IMAGE_PATH = os.path.join("assets", "images", "darbuka_stage.png")

    # 3B darbuka görselindeki merkez (cx, cy) ve deri/kasnak yarıçap oranları
    CX_RATIO = 0.4992
    CY_RATIO = 0.4958
    R_SKIN_RATIO = 0.3722
    R_RIM_RATIO = 0.4056
    DUM_INNER_RATIO = 0.45  # Deri yarıçapının iç %45'i DÜM, dış %55'i TEK/KA bölgesi

    # Darbuka üzerinde çizilecek yarı saydam Sıcak Altın el iskeleti kemik bağlantıları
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
        # Her elin o an kilitli olduğu darbuka bölgesi ("DUM", "TEK", "KA", "LIFTED" veya None)
        self.active_zones = {}
        self.last_played = "Ritim bekleniyor..."
        self.last_vy = 0.0
        self.last_volume = 0.0
        self.impact_effects = []
        # Sol ve sağ kanatlardaki 10'ar canlı ekolayzer çubuğunun anlık seviyeleri [0.0 - 1.0]
        self.eq_bars = np.zeros(10, dtype=np.float32)
        self.last_hit_time = 0.0
        self._last_frame_t = time.perf_counter()
        self._stage_cache = {}
        self._stage_raw = self._load_stage_image()

    def _load_stage_image(self) -> np.ndarray | None:
        """3B işlemeli darbuka görselini diskten yükler."""
        if os.path.exists(self.STAGE_IMAGE_PATH):
            data = np.fromfile(self.STAGE_IMAGE_PATH, dtype=np.uint8)
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        return None

    def _get_stage_canvas(self, w: int, h: int) -> np.ndarray | None:
        """Darbuka sahnesini ekran boyutuna bir kez ölçekleyip önbellekte saklar."""
        if self._stage_raw is None:
            return None
        key = (w, h)
        if key not in self._stage_cache:
            self._stage_cache[key] = cv2.resize(self._stage_raw, (w, h), interpolation=cv2.INTER_AREA)
        return self._stage_cache[key]

    def reset(self):
        """Mod geçişlerinde aktif kilitleri, efektleri ve ekolayzer seviyelerini sıfırlar."""
        self.active_zones.clear()
        self.impact_effects.clear()
        self.eq_bars[:] = 0.0

    @staticmethod
    def _get_strike_point(finger: dict, w: int, h: int) -> tuple[int, int]:
        """
        İşaret Parmağı (#8) ve Orta Parmak (#12) uçlarının ortasını vuruş noktası
        olarak döndürür; iki parmak ortalaması kenar vuruşlarını daha kararlı kılar.
        """
        lms = finger.get("landmarks")
        if lms and len(lms) > 12:
            hx = int((lms[8][0] + lms[12][0]) * 0.5 * w)
            hy = int((lms[8][1] + lms[12][1]) * 0.5 * h)
            return hx, hy
        return finger["x"], finger["y"]

    def _classify_zone(self, x: int, y: int, cx: int, cy: int, r_skin: int, r_rim: int) -> str | None:
        """
        Eşmerkezli Bölge Sınıflandırması (Radial Hit-Zone):
        - Kasnak dışındaysa None
        - Merkeze mesafe <= 0.45 * r_skin ise 'DUM'
        - Dış halkada sağ taraf 'TEK', sol taraf 'KA'
        """
        dist = float(np.hypot(x - cx, y - cy))
        if dist > r_rim:
            return None
        if dist <= r_skin * self.DUM_INNER_RATIO:
            return "DUM"
        return "TEK" if x >= cx else "KA"

    def _pulse_equalizer(self, zone: str, volume: float):
        """Vurulan tınıya göre bas/tiz karakterli ekolayzer profilini vuruş şiddetiyle ölçekler."""
        if zone == "DUM":
            # Bas ağırlıklı profil: dış/alt bantlar yüksek
            profile = np.array([0.55, 0.78, 0.95, 1.0, 0.92, 0.75, 0.55, 0.40, 0.28, 0.20], dtype=np.float32)
        elif zone == "SLAP":
            # Patlayıcı şaplak: tüm frekans bandı dolu
            profile = np.array([0.85, 0.95, 1.0, 0.92, 0.88, 0.95, 1.0, 0.85, 0.75, 0.65], dtype=np.float32)
        else:  # TEK / KA (parlak tiz ağırlıklı profil)
            profile = np.array([0.22, 0.35, 0.48, 0.65, 0.85, 0.98, 1.0, 0.88, 0.70, 0.50], dtype=np.float32)
        self.eq_bars = np.maximum(self.eq_bars, profile * float(np.clip(volume, 0.3, 1.0)))

    def _draw_side_equalizers(self, frame: np.ndarray, dt: float):
        """
        Ekranın sol ve sağ boşluklarında vuruşla zıplayıp üstel olarak yumuşakça
        sönümlenen simetrik Sıcak Altın stüdyo ekolayzer çubuklarını çizer.
        """
        h, w, _ = frame.shape
        # Kare hızından bağımsız (dt tabanlı) doğal üstel sönümlenme
        self.eq_bars *= float(np.exp(-6.5 * dt))

        mid_y = int(h * 0.50)
        max_half_h = int(h * 0.17)
        bar_w = 8
        bar_gap = 14
        num = len(self.eq_bars)

        left_start_x = int(w * 0.065)
        right_end_x = int(w * 0.935)

        for i in range(num):
            val = float(self.eq_bars[i])
            half_h = max(6, int(6 + val * max_half_h))
            # Sakin durumda koyu bronz, vuruş anında parlak Sıcak Altın renk geçişi (BGR)
            b = int(42 + 65 * val)
            g = int(68 + 132 * val)
            r = int(95 + 155 * val)
            color = (b, g, r)

            # Sol kanat ve sağ kanat simetrik çubukları
            lx = left_start_x + i * (bar_w + bar_gap)
            cv2.line(frame, (lx, mid_y - half_h), (lx, mid_y + half_h), color, bar_w, cv2.LINE_AA)

            rx = right_end_x - i * (bar_w + bar_gap)
            cv2.line(frame, (rx, mid_y - half_h), (rx, mid_y + half_h), color, bar_w, cv2.LINE_AA)

        # Darbuka derisini kirletmeden dış kanatlarda sade bölge hatırlatıcıları
        draw_text_tr(frame, "SOL KENAR • KA", left_start_x + 95, mid_y + max_half_h + 34, size=12, color=(125, 132, 148), bold=True, align="center")
        draw_text_tr(frame, "SAĞ KENAR • TEK", right_end_x - 95, mid_y + max_half_h + 34, size=12, color=(125, 132, 148), bold=True, align="center")
        draw_text_tr(frame, "MERKEZ • DÜM / SLAP", left_start_x + 95, mid_y + max_half_h + 54, size=11, color=(105, 112, 128), bold=False, align="center")

    def _draw_impact_effects(self, frame: np.ndarray, now: float):
        """Temas noktasındaki Flash FX ve Ripple şok dalgasını tek geçişli toplamsal katmanda çizer."""
        if not self.impact_effects:
            return

        fx_layer = np.zeros_like(frame)
        active = []

        for fx in self.impact_effects:
            elapsed = now - fx["start_t"]
            if elapsed >= fx["duration"]:
                continue

            progress = elapsed / fx["duration"]
            fade = 1.0 - progress
            cx, cy, vol = fx["x"], fx["y"], fx["vol"]

            # Flash FX (İlk 0.13 saniyede parlak altın temas patlaması)
            if elapsed < 0.13:
                f_fade = 1.0 - (elapsed / 0.13)
                f_r = int((20 + 32 * vol) * f_fade)
                if f_r > 2:
                    cv2.circle(fx_layer, (cx, cy), f_r, tuple(int(c * f_fade) for c in (110, 215, 255)), -1, cv2.LINE_AA)
                    cv2.circle(fx_layer, (cx, cy), max(2, f_r // 2), tuple(int(255 * f_fade) for _ in range(3)), -1, cv2.LINE_AA)

            # Ripple Effect (Dışarı doğru büyüyüp incelen şok halkası)
            cur_r = int(fx["start_r"] + (fx["max_r"] - fx["start_r"]) * progress)
            thick = max(1, int(fx["thickness"] * (1.0 - 0.65 * progress)))
            ring_c = tuple(int(c * fade) for c in fx["color"])
            cv2.circle(fx_layer, (cx, cy), cur_r, ring_c, thick, cv2.LINE_AA)
            active.append(fx)

        self.impact_effects = active
        cv2.add(frame, fx_layer, dst=frame)

    def _draw_cursors(self, frame: np.ndarray, fingers: list[dict]):
        """Darbuka üzerinde 21 eklemli yarı saydam Sıcak Altın el iskeleti ve vuruş imlecini çizer."""
        if not fingers:
            return
        h, w, _ = frame.shape

        # 1. Yarı saydam 21 eklemli Sıcak Altın el iskeleti (Piyano ile aynı stüdyo estetiği)
        hand_overlay = frame.copy()
        has_hand = False
        for finger in fingers:
            lms = finger.get("landmarks")
            if not lms:
                continue
            has_hand = True
            pts = [(int(nx * w), int(ny * h)) for nx, ny in lms]
            for i, j in self.HAND_CONNECTIONS:
                cv2.line(hand_overlay, pts[i], pts[j], (45, 95, 148), 6, cv2.LINE_AA)
                cv2.line(hand_overlay, pts[i], pts[j], (115, 205, 250), 2, cv2.LINE_AA)
            for px, py in pts:
                cv2.circle(hand_overlay, (px, py), 5, (45, 95, 148), -1, cv2.LINE_AA)
                cv2.circle(hand_overlay, (px, py), 3, (195, 235, 255), -1, cv2.LINE_AA)

        if has_hand:
            cv2.addWeighted(hand_overlay, 0.72, frame, 0.28, 0, frame)

        # 2. İşaret (#8) ve orta (#12) parmak ortasındaki vuruş noktası imleci
        for finger in fingers:
            hx, hy = self._get_strike_point(finger, w, h)
            cv2.circle(frame, (hx, hy), 18, (85, 175, 235), 2, cv2.LINE_AA)
            cv2.circle(frame, (hx, hy), 9, (110, 210, 252), -1, cv2.LINE_AA)
            cv2.circle(frame, (hx, hy), 4, (255, 255, 255), -1, cv2.LINE_AA)

    def update_and_draw(
        self,
        frame: np.ndarray,
        fingers: list[dict],
        cam_preview: np.ndarray | None = None,
    ):
        """
        Eşmerkezli bölge kontrolü, yerinde tekrar vuruş (Tap-in-Place), hız tabanlı
        ses seviyesi ve 5 katmanlı 3B darbuka sahnesi çizimini yürütür.
        """
        h, w, _ = frame.shape
        now = time.perf_counter()
        dt = max(1e-3, now - self._last_frame_t)
        self._last_frame_t = now

        cx = int(self.CX_RATIO * w)
        cy = int(self.CY_RATIO * h)
        r_skin = int(self.R_SKIN_RATIO * h)
        r_rim = int(self.R_RIM_RATIO * h)

        current_hands = set()

        # EŞMERKEZLİ BÖLGE ÇAKIŞMASI + YERİNDE HIZLI RİTİM (Tap-in-Place) + DEBOUNCING
        for finger in fingers:
            hand_id = finger["hand"]
            hx, hy = self._get_strike_point(finger, w, h)
            vy = finger.get("vy", 0.0)
            current_hands.add(hand_id)

            zone = self._classify_zone(hx, hy, cx, cy, r_skin, r_rim)
            prev_zone = self.active_zones.get(hand_id)

            # Yerinde hızlı ritim (DÜM - DÜM / TEK - TEK):
            # El aynı bölgedeyken hafifçe yukarı kalkarsa (vy < -75) 'LIFTED' durumuna geç;
            # böylece el darbukadan çıkmadan tekrar aşağı indiğinde (vy > 100) yeni vuruş çalar.
            if zone is not None and zone == prev_zone and vy < -75.0:
                self.active_zones[hand_id] = "LIFTED"
                continue

            should_trigger = False
            if zone is not None:
                if prev_zone == "LIFTED":
                    should_trigger = vy > 100.0
                elif zone != prev_zone:
                    should_trigger = True

            if should_trigger:
                speed = max(0.0, abs(vy))
                volume = float(np.interp(speed, [70.0, 1050.0], [0.32, 1.0]))

                # Bölge ve vuruş hızına göre çalınacak darbuka sesini seç
                if zone == "DUM" and speed >= 900.0:
                    sound_key, display_name, eq_tag = "DarbukaSlap", "SLAP (Sert Merkez)", "SLAP"
                    fx_color, max_r = (65, 160, 255), int(r_skin * 0.95)
                elif zone == "DUM":
                    sound_key, display_name, eq_tag = "DarbukaDum", "DÜM (Derin Bas)", "DUM"
                    fx_color, max_r = (95, 195, 245), int(r_skin * 0.85)
                elif zone == "TEK":
                    sound_key, display_name, eq_tag = "DarbukaTek", "TEK (Sağ Kenar)", "TEK"
                    fx_color, max_r = (145, 225, 255), int(r_skin * 0.48)
                else:
                    sound_key, display_name, eq_tag = "DarbukaKa", "KA (Sol Kenar)", "KA"
                    fx_color, max_r = (145, 225, 255), int(r_skin * 0.45)

                self.sound_engine.play_drum(sound_key, volume=volume)
                self._pulse_equalizer(eq_tag, volume)
                self.last_played = display_name
                self.last_vy = speed
                self.last_volume = volume
                self.last_hit_time = now

                self.impact_effects.append(
                    {
                        "x": hx,
                        "y": hy,
                        "start_t": now,
                        "duration": 0.40 if zone == "DUM" else 0.28,
                        "start_r": 16,
                        "max_r": max_r,
                        "thickness": int(3 + 5 * volume),
                        "color": fx_color,
                        "vol": volume,
                    }
                )
                self.active_zones[hand_id] = zone
            elif zone is None:
                self.active_zones[hand_id] = None

        # Kameradan çıkan ellerin durum kilitlerini temizle
        for hand_id in list(self.active_zones.keys()):
            if hand_id not in current_hands:
                del self.active_zones[hand_id]

        # KATMAN 1: ARKA PLAN + TEMİZ 3B İŞLEMELİ TÜRK DARBUKASI SAHNESİ
        stage_bg = self._get_stage_canvas(w, h)
        if stage_bg is not None:
            if self.bg_engine.current_mode == BackgroundEngine.MODE_DARK_STUDIO:
                frame[:] = stage_bg
            else:
                self.bg_engine.apply(frame)
                cv2.addWeighted(stage_bg, 0.76, frame, 0.40, 0, frame)
        else:
            self.bg_engine.apply(frame)

        # KATMAN 2: SOL VE SAĞ KANATLARDA CANLI SİMETRİK SICAK ALTIN EKOLAYZER
        self._draw_side_equalizers(frame, dt)

        # KATMAN 3: FLASH FX VE RIPPLE ŞOK DALGASI
        self._draw_impact_effects(frame, now)

        # KATMAN 4: SICAK ALTIN PARMAK UCU İMLEÇLERİ
        self._draw_cursors(frame, fingers)

        # KATMAN 5: SAĞ ÜST YUVARLAK KAMERA ÖNİZLEMESİ VE ALT BİLGİ ÇUBUĞU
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

        # Alt bilgi çubuğu (son vuruş, dikey hız v_y ve % şiddet barı)
        bar_h = 48
        by1, by2 = h - bar_h - 14, h - 14
        bx1, bx2 = int(w * 0.16), int(w * 0.84)
        draw_rounded_panel(frame, bx1, by1, bx2, by2, radius=18, fill_color=(16, 18, 26), alpha=0.84)

        mid_y = (by1 + by2) // 2
        draw_text_tr(frame, f"Vuruş: {self.last_played}", bx1 + 22, mid_y, size=15, color=(240, 244, 252), bold=True)

        vol_pct = int(self.last_volume * 100)
        draw_text_tr(
            frame,
            f"Hız: {self.last_vy:.0f} px/s  |  Şiddet: %{vol_pct}",
            bx2 - 196,
            mid_y,
            size=13,
            color=(175, 190, 210),
            bold=False,
            align="right",
        )

        vx1, vx2 = bx2 - 178, bx2 - 22
        vy1, vy2 = mid_y - 6, mid_y + 6
        draw_rounded_panel(frame, vx1, vy1, vx2, vy2, radius=6, fill_color=(45, 50, 65), alpha=0.95, border_color=None)
        fill_w = int((vx2 - vx1) * self.last_volume)
        if fill_w > 6:
            bar_color = (95, 195, 245) if self.last_volume < 0.7 else (55, 155, 255)
            draw_rounded_panel(frame, vx1, vy1, vx1 + fill_w, vy2, radius=6, fill_color=bar_color, alpha=1.0, border_color=None)


if __name__ == "__main__":
    # Bu dosya tek başına çalıştırıldığında yalnızca Darbuka modunu test eder
    from hand_tracker import HandTracker
    from sound_engine import SoundEngine

    print("Darbuka Modu (Canlı Ekolayzer + Temiz 3B Sahne) başlatılıyor... [B]: Arka Plan | [Q]: Çıkış")
    cap = open_camera(1280, 720)
    tracker = HandTracker()
    sound = SoundEngine()
    bg = BackgroundEngine(overlay_darkness=0.65)
    darbuka = DarbukaMode(sound, bg_engine=bg)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        cam_preview = frame.copy()
        fingers = tracker.process_frame(frame, draw_landmarks=False)
        darbuka.update_and_draw(frame, fingers, cam_preview=cam_preview)

        cv2.imshow("Air Studio - Darbuka Modu (B: Arka Plan | Q: Cikis)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key in (ord("b"), ord("B")):
            print(f"Arka plan değiştirildi -> {bg.toggle_mode()}")

    cap.release()
    cv2.destroyAllWindows()
