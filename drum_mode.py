"""
drum_mode.py - Sanal Davul (Bateri) Enstrüman Modülü
----------------------------------------------------
6 parçalı 3B akustik bateri sahnesini (Crash, High Tom, Low Tom, Hi-Hat, Snare, Kick) yönetir.
Temel mekanikler:
- Bilek (0) -> Avuç İçi (9) ekseninde ileri uzanan ahşap/altın sanal bagetler.
- Öklid mesafesiyle dairesel davul/zil çakışma kontrolü (np.hypot <= r).
- Sayısal dikey hız türevine (v_y) göre %30–%100 dinamik ses seviyesi (velocity).
- Temas noktasında tek geçişli Flash FX ışık patlaması ve yayılan Ripple şok dalgası.
"""

import os
import time
import cv2
import numpy as np
from background_engine import BackgroundEngine
from ui_helper import draw_camera_circle, draw_rounded_panel, draw_text_tr, open_camera


class DrumMode:
    """
    3B Stüdyo Bateri Modülü.
    Çizim sırası:
    1. Arka Plan & 3B Bateri Sahnesi (assets/images/drum_kit.png)
    2. Davul/Zil Etiketleri
    3. Vektörel Sanal Bagetler ve Hareket Kuyruğu (Motion Trail)
    4. Tek Geçişli Vuruş Efektleri (Parlama, Flash FX ve Ripple Şok Dalgası)
    5. Modern HUD Paneli & Sağ Üst Yuvarlak El Takibi Dairesi
    """

    KIT_IMAGE_PATH = os.path.join("assets", "images", "drum_kit.png")

    # 3B bateri görselindeki 6 parçanın normalize merkez (cx, cy) ve yarıçap (r) oranları
    KIT_ZONES = [
        {"name": "Crash",   "label": "CRASH",    "sub": '18" Bronz Zil', "cx": 0.251, "cy": 0.260, "r": 0.193},
        {"name": "HighTom", "label": "HIGH TOM", "sub": '12" Üst Tom',   "cx": 0.430, "cy": 0.365, "r": 0.117},
        {"name": "LowTom",  "label": "LOW TOM",  "sub": '14" Derin Tom', "cx": 0.590, "cy": 0.372, "r": 0.132},
        {"name": "HiHat",   "label": "HI-HAT",   "sub": '14" İkili Zil', "cx": 0.771, "cy": 0.365, "r": 0.156},
        {"name": "Snare",   "label": "SNARE",    "sub": '14" Trampet',   "cx": 0.388, "cy": 0.676, "r": 0.140},
        {"name": "Kick",    "label": "KICK",     "sub": '22" Bas Davul', "cx": 0.673, "cy": 0.704, "r": 0.171},
    ]

    def __init__(self, sound_engine, bg_engine: BackgroundEngine | None = None):
        self.sound_engine = sound_engine
        self.bg_engine = bg_engine if bg_engine is not None else BackgroundEngine()
        # Her elin o an kilitli olduğu davul parçasını saklar (Debouncing)
        self.active_pads = {}
        # Vurulan parçanın kenar parlamasını 0.24 sn göstermek için son vuruş zamanları
        self.pad_flash_time = {}
        self.last_played = "Vuruş bekleniyor..."
        self.last_vy = 0.0         # Alt HUD çubuğunda gösterilen son dikey hız (px/s)
        self.last_volume = 0.0     # Hızdan hesaplanan son dinamik ses şiddeti [0.30 - 1.0]
        self.impact_effects = []   # Ekranda aktif olarak genişleyen Flash FX / Ripple listesi
        self._kit_cache = {}       # Ölçeklenmiş bateri görselini bellekte tutan önbellek
        self._kit_raw = self._load_kit_image()

    def _load_kit_image(self) -> np.ndarray | None:
        """3B bateri sahnesini diskten yükler (Türkçe yol uyumlu np.fromfile ile)."""
        if os.path.exists(self.KIT_IMAGE_PATH):
            data = np.fromfile(self.KIT_IMAGE_PATH, dtype=np.uint8)
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        return None

    def _get_kit_canvas(self, w: int, h: int) -> np.ndarray | None:
        """Bateri görselini ekran boyutuna bir kez ölçekleyip önbellekten döndürür."""
        if self._kit_raw is None:
            return None
        key = (w, h)
        if key not in self._kit_cache:
            self._kit_cache[key] = cv2.resize(self._kit_raw, (w, h), interpolation=cv2.INTER_AREA)
        return self._kit_cache[key]

    def reset(self):
        """Mod geçişlerinde aktif durum kilitlerini ve efektleri temizler."""
        self.active_pads.clear()
        self.pad_flash_time.clear()
        self.impact_effects.clear()

    def _get_pieces(self, w: int, h: int) -> list[dict]:
        """Oransal davul vuruş alanlarını ekranın mevcut (w, h) piksel koordinatlarına çevirir."""
        return [
            {
                "name": z["name"],
                "label": z["label"],
                "sub": z["sub"],
                "cx": int(z["cx"] * w),
                "cy": int(z["cy"] * h),
                "r": int(z["r"] * h),
            }
            for z in self.KIT_ZONES
        ]

    def _draw_drumsticks_and_trails(self, frame: np.ndarray, fingers: list[dict]):
        """HandTracker'dan gelen vektörel baget ucuyla ahşap/altın baget ve ışık kuyruğu çizer."""
        for finger in fingers:
            fx, fy = finger["x"], finger["y"]
            palm_x = finger.get("palm_x", fx)
            palm_y = finger.get("palm_y", fy + 70)
            stick_x = finger.get("stick_x", fx)
            stick_y = finger.get("stick_y", fy)
            trail = finger.get("trail", [])

            # 1. Baget ucunun son 8 karesinden incelerek kaybolan hareket kuyruğu (Motion Trail)
            if len(trail) >= 2:
                for i in range(1, len(trail)):
                    ratio = i / float(len(trail))
                    thickness = max(2, int(7 * ratio))
                    color = (int(90 + 145 * ratio), int(180 + 70 * ratio), 255)
                    cv2.line(frame, trail[i - 1], trail[i], color, thickness, cv2.LINE_AA)

            # 2. Üç katmanlı ahşap + metalik parlama gövdeli sanal baget
            cv2.line(frame, (palm_x, palm_y), (stick_x, stick_y), (18, 22, 30), 12, cv2.LINE_AA)    # Dış gölge
            cv2.line(frame, (palm_x, palm_y), (stick_x, stick_y), (68, 138, 210), 7, cv2.LINE_AA)   # Ahşap gövde
            cv2.line(frame, (palm_x, palm_y), (stick_x, stick_y), (185, 228, 252), 2, cv2.LINE_AA)  # Vernik yansıma

            # 3. Bagetin en ucundaki parlak vuruş topuzu (temas noktası)
            cv2.circle(frame, (stick_x, stick_y), 13, (65, 195, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, (stick_x, stick_y), 8, (145, 232, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (stick_x, stick_y), 4, (255, 255, 255), -1, cv2.LINE_AA)

    def _draw_impact_effects(self, frame: np.ndarray, pieces: list[dict], now: float):
        """
        Tüm aktif vuruş parlamalarını, Flash FX ışık patlamasını ve Ripple şok dalgalarını
        TEK bir boş katmanda toplayıp cv2.add ile hızlı toplamsal (additive) ışık olarak ekler.
        """
        # Aktif efekt veya parlama yoksa boş katman ayırmadan çık (bellek/FPS optimizasyonu)
        if not self.pad_flash_time and not self.impact_effects:
            return

        fx_layer = np.zeros_like(frame)
        has_fx = False

        # Vurulan davul/zilin çevresinde 0.24 sn sönümlenen Sıcak Altın kenar parlaması
        for p in pieces:
            hit_t = self.pad_flash_time.get(p["name"], -1.0)
            elapsed = now - hit_t
            if 0.0 <= elapsed < 0.24:
                fade = 1.0 - (elapsed / 0.24)
                glow_c = tuple(int(c * fade) for c in (95, 195, 245))
                cv2.circle(fx_layer, (p["cx"], p["cy"]), p["r"], glow_c, 6, cv2.LINE_AA)
                cv2.circle(
                    fx_layer,
                    (p["cx"], p["cy"]),
                    int(p["r"] * 0.96),
                    tuple(int(c * fade * 0.30) for c in (90, 185, 240)),
                    -1,
                    cv2.LINE_AA,
                )
                has_fx = True

        # Temas noktasındaki Flash FX (ilk 0.12 sn) ve genişleyen Ripple şok halkası
        active = []
        for fx in self.impact_effects:
            elapsed = now - fx["start_t"]
            if elapsed >= fx["duration"]:
                continue

            has_fx = True
            progress = elapsed / fx["duration"]
            fade = 1.0 - progress
            cx, cy, vol = fx["x"], fx["y"], fx["vol"]

            if elapsed < 0.12:
                flash_fade = 1.0 - (elapsed / 0.12)
                flash_r = int((18 + 28 * vol) * flash_fade)
                if flash_r > 2:
                    cv2.circle(fx_layer, (cx, cy), flash_r, tuple(int(c * flash_fade) for c in (140, 240, 255)), -1, cv2.LINE_AA)
                    cv2.circle(fx_layer, (cx, cy), max(2, flash_r // 2), tuple(int(255 * flash_fade) for _ in range(3)), -1, cv2.LINE_AA)

            cur_r = int(fx["start_r"] + (fx["max_r"] - fx["start_r"]) * progress)
            ring_thick = max(1, int(fx["thickness"] * (1.0 - 0.65 * progress)))
            ring_color = tuple(int(c * fade) for c in fx["color"])
            cv2.circle(fx_layer, (cx, cy), cur_r, ring_color, ring_thick, cv2.LINE_AA)
            active.append(fx)

        self.impact_effects = active
        if has_fx:
            cv2.add(frame, fx_layer, dst=frame)
        else:
            self.pad_flash_time.clear()

    def update_and_draw(
        self,
        frame: np.ndarray,
        fingers: list[dict],
        cam_preview: np.ndarray | None = None,
    ):
        """
        Baget ucu çakışma kontrolü, dikey hıza (v_y) göre dinamik ses çalma
        ve 5 katmanlı 3B bateri sahnesi çizimini gerçekleştirir.
        """
        h, w, _ = frame.shape
        now = time.perf_counter()
        pieces = self._get_pieces(w, h)
        current_hands = set()

        # ÇAKIŞMA TESPİTİ (Collision Detection), DİNAMİK SES (v_y) VE DURUM KİLİDİ (Debouncing)
        for finger in fingers:
            hand_id = finger["hand"]
            sx = finger.get("stick_x", finger["x"])
            sy = finger.get("stick_y", finger["y"])
            vy = finger.get("stick_vy", finger.get("vy", 0.0))
            current_hands.add(hand_id)

            # Öklid mesafesiyle baget ucunun hangi dairesel davul/zil içinde olduğunu bul
            hit_piece = None
            for p in pieces:
                if np.hypot(sx - p["cx"], sy - p["cy"]) <= p["r"]:
                    hit_piece = p
                    break

            hit_name = hit_piece["name"] if hit_piece else None
            prev_name = self.active_pads.get(hand_id)

            # Yalnızca baget ucu yeni bir davul/zile girdiğinde tetikle (Debouncing)
            if hit_name is not None and hit_name != prev_name:
                # Dikey hız büyüklüğünü [80 - 1100 px/s] aralığından [%30 - %100] sese ölçekle
                speed = max(0.0, abs(vy))
                volume = float(np.interp(speed, [80.0, 1100.0], [0.30, 1.0]))

                self.sound_engine.play_drum(hit_name, volume=volume)
                self.pad_flash_time[hit_name] = now
                self.last_played = f"{hit_piece['label']} ({hit_piece['sub']})"
                self.last_vy = speed
                self.last_volume = volume

                # Vuruş şiddetine göre büyüyen ve kalınlaşan şok dalgası kaydı oluştur
                fx_color = (105, 200, 248) if volume < 0.7 else (65, 165, 255)
                self.impact_effects.append(
                    {
                        "x": sx,
                        "y": sy,
                        "start_t": now,
                        "duration": 0.36,
                        "start_r": 12,
                        "max_r": int(hit_piece["r"] * (0.65 + 0.55 * volume)),
                        "thickness": int(3 + 5 * volume),
                        "color": fx_color,
                        "vol": volume,
                    }
                )

            self.active_pads[hand_id] = hit_name

        # Kameradan çıkan ellerin durum kilitlerini temizle
        for hand_id in list(self.active_pads.keys()):
            if hand_id not in current_hands:
                del self.active_pads[hand_id]

        # KATMAN 1 & 2: ARKA PLAN + 3B GERÇEKÇİ STÜDYO BATERİ SAHNESİ
        kit_bg = self._get_kit_canvas(w, h)
        if kit_bg is not None:
            if self.bg_engine.current_mode == BackgroundEngine.MODE_DARK_STUDIO:
                frame[:] = kit_bg
            else:
                # Dark Overlay AR: %65 karartılmış kamera silüeti + 3B bateri sahnesi
                self.bg_engine.apply(frame)
                cv2.addWeighted(kit_bg, 0.72, frame, 0.45, 0, frame)
        else:
            self.bg_engine.apply(frame)

        # Her davul/zil parçasının üzerinde sade Türkçe etiketler
        for p in pieces:
            is_dark_head = p["name"] == "Kick"
            lbl_color = (225, 230, 240) if is_dark_head else (55, 58, 68)
            ty = p["cy"] + int(p["r"] * 0.52) if p["name"] in ("Crash", "HiHat") else p["cy"]
            draw_text_tr(frame, p["label"], p["cx"], ty, size=14, color=lbl_color, bold=True, align="center")

        # KATMAN 3: SANAL BAGETLER VE HAREKET KUYRUĞU
        self._draw_drumsticks_and_trails(frame, fingers)

        # KATMAN 4: VURUŞ PARLAMASI, FLASH FX VE RIPPLE ŞOK DALGASI
        self._draw_impact_effects(frame, pieces, now)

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

        # Alt bilgi çubuğu (son vurulan parça, dikey hız v_y ve % şiddet barı)
        bar_h = 48
        by1, by2 = h - bar_h - 14, h - 14
        bx1, bx2 = int(w * 0.16), int(w * 0.84)
        draw_rounded_panel(frame, bx1, by1, bx2, by2, radius=18, fill_color=(16, 18, 26), alpha=0.84)

        mid_y = (by1 + by2) // 2
        draw_text_tr(frame, f"Çalınan: {self.last_played}", bx1 + 22, mid_y, size=15, color=(240, 244, 252), bold=True)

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

        # Vuruş şiddetine göre dolan Sıcak Altın ilerleme çubuğu
        vx1, vx2 = bx2 - 178, bx2 - 22
        vy1, vy2 = mid_y - 6, mid_y + 6
        draw_rounded_panel(frame, vx1, vy1, vx2, vy2, radius=6, fill_color=(45, 50, 65), alpha=0.95, border_color=None)
        fill_w = int((vx2 - vx1) * self.last_volume)
        if fill_w > 6:
            bar_color = (95, 195, 245) if self.last_volume < 0.7 else (55, 155, 255)
            draw_rounded_panel(frame, vx1, vy1, vx1 + fill_w, vy2, radius=6, fill_color=bar_color, alpha=1.0, border_color=None)


if __name__ == "__main__":
    # Bu dosya tek başına çalıştırıldığında yalnızca Davul modunu test eder
    from hand_tracker import HandTracker
    from sound_engine import SoundEngine

    print("Davul Modu (3B Stüdyo Bateri) başlatılıyor... Arka plan için 'B', çıkmak için 'Q' tuşuna basın.")
    cap = open_camera(1280, 720)
    tracker = HandTracker()
    sound = SoundEngine()
    bg = BackgroundEngine(overlay_darkness=0.65)
    drum = DrumMode(sound, bg_engine=bg)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        cam_preview = frame.copy()
        fingers = tracker.process_frame(frame, draw_landmarks=False)
        drum.update_and_draw(frame, fingers, cam_preview=cam_preview)

        cv2.imshow("Air Studio - Davul Modu (B: Arka Plan | Q: Cikis)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key in (ord("b"), ord("B")):
            print(f"Arka plan değiştirildi -> {bg.toggle_mode()}")

    cap.release()
    cv2.destroyAllWindows()
