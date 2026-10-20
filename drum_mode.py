import time
import cv2
import numpy as np
from background_engine import BackgroundEngine


class DrumMode:
    """
    Sanal Davul Modülü.
    - Çizim Katmanları Sırası:
      1. Arka Plan (BackgroundEngine: 'Dark Overlay AR' veya 'Dark Studio')
      2. Enstrüman Kaplamaları (3B Krom Drum Rack + 6 Parçalı 3B Davul/Zil Kokpiti)
      3. Sanal Bagetler (Avuç İçi P9 -> İşaret Parmağı P8 vektörel uzatılmış baget + Motion Trail)
      4. Efektler (Temas noktasında Flash FX ışık patlaması ve Ripple şok dalgası)
      5. HUD Paneli (Üst bilgi barı ve alt canlı hız/şiddet telemetri paneli)
    """

    def __init__(self, sound_engine, bg_engine: BackgroundEngine | None = None):
        self.sound_engine = sound_engine
        self.bg_engine = bg_engine if bg_engine is not None else BackgroundEngine()
        # Her elin o an kilitli olduğu davul parçasını saklar (Debouncing)
        self.active_pads = {}  # {"Right": "Snare", "Left": None}
        self.last_played = "Henuz calinmadi"
        self.last_vy = 0.0      # Son vuruştaki dikey hız (v_y = dy / dt)
        self.last_volume = 0.0  # Dikey hıza göre hesaplanan dinamik ses şiddeti [0.30 - 1.0]
        self.impact_effects = []  # Vuruş noktasındaki Flash FX ve Ripple dalgaları listesi
        self._sprite_cache = {}  # 3B davul/zil dokularını performans için önbellekte tutar

    def _get_kit_pieces(self, w: int, h: int) -> list[dict]:
        """6 parçalı yarım ay (kokpit) davul dizilimini döndürür."""
        m = min(w, h)
        return [
            {
                "name": "Crash",
                "label": "CRASH",
                "sub": "18\" Zil",
                "kind": "cymbal",
                "cx": int(w * 0.16),
                "cy": int(h * 0.30),
                "r": int(m * 0.13),
            },
            {
                "name": "HighTom",
                "label": "HIGH TOM",
                "sub": "12\" Ust Tom",
                "kind": "tom",
                "cx": int(w * 0.39),
                "cy": int(h * 0.25),
                "r": int(m * 0.115),
            },
            {
                "name": "LowTom",
                "label": "LOW TOM",
                "sub": "14\" Derin Tom",
                "kind": "tom",
                "cx": int(w * 0.61),
                "cy": int(h * 0.25),
                "r": int(m * 0.12),
            },
            {
                "name": "HiHat",
                "label": "HI-HAT",
                "sub": "14\" Zil",
                "kind": "cymbal",
                "cx": int(w * 0.84),
                "cy": int(h * 0.30),
                "r": int(m * 0.125),
            },
            {
                "name": "Snare",
                "label": "SNARE",
                "sub": "14\" Trampet",
                "kind": "snare",
                "cx": int(w * 0.29),
                "cy": int(h * 0.57),
                "r": int(m * 0.145),
            },
            {
                "name": "Kick",
                "label": "KICK",
                "sub": "22\" Bas Davul",
                "kind": "kick",
                "cx": int(w * 0.67),
                "cy": int(h * 0.58),
                "r": int(m * 0.165),
            },
        ]

    def _draw_drum_rack(self, frame: np.ndarray, pieces: list[dict]):
        """Davulları birbirine bağlayan 3 boyutlu krom sahne kafesini (Drum Rack) çizer."""
        h, w, _ = frame.shape
        rack_y = int(h * 0.83)

        # Sol ve sağ ana dikey sahne direkleri
        left_x, right_x = int(w * 0.12), int(w * 0.88)
        for rx in (left_x, right_x):
            cv2.line(frame, (rx, int(h * 0.22)), (rx, rack_y), (70, 75, 85), 12, cv2.LINE_AA)
            cv2.line(frame, (rx - 2, int(h * 0.22)), (rx - 2, rack_y), (210, 215, 225), 4, cv2.LINE_AA)

        # Tüm kiti birbirine bağlayan kavisli yatay krom sahne barı
        pts = np.array(
            [
                [left_x, int(h * 0.44)],
                [int(w * 0.35), int(h * 0.39)],
                [int(w * 0.65), int(h * 0.39)],
                [right_x, int(h * 0.44)],
            ],
            dtype=np.int32,
        )
        cv2.polylines(frame, [pts], False, (65, 70, 80), 12, cv2.LINE_AA)
        cv2.polylines(frame, [pts], False, (215, 220, 230), 4, cv2.LINE_AA)

        # Her davul/zilden ana kafese inen krom bağlantı kolları ve kelepçeleri
        for p in pieces:
            cx, cy = p["cx"], p["cy"]
            anchor_y = int(h * 0.41) if cy < int(h * 0.42) else rack_y
            cv2.line(frame, (cx, cy), (cx, anchor_y), (75, 80, 90), 8, cv2.LINE_AA)
            cv2.line(frame, (cx - 1, cy), (cx - 1, anchor_y), (220, 225, 235), 2, cv2.LINE_AA)
            cv2.rectangle(
                frame, (cx - 10, anchor_y - 7), (cx + 10, anchor_y + 7), (45, 50, 60), -1
            )
            cv2.rectangle(
                frame, (cx - 10, anchor_y - 7), (cx + 10, anchor_y + 7), (180, 185, 195), 1
            )

    def _build_sprite(self, kind: str, r: int, is_hit: bool) -> tuple[np.ndarray, np.ndarray]:
        """3B gölgeli, metalik yansımalı gerçekçi davul/zil dokusunu üretir ve önbelleğe alır."""
        key = (kind, r, is_hit)
        if key in self._sprite_cache:
            return self._sprite_cache[key]

        pad = 16
        size = 2 * (r + pad)
        center = r + pad

        y, x = np.ogrid[:size, :size]
        dx, dy = x - center, y - center
        dist = np.sqrt(dx * dx + dy * dy)
        norm_r = dist / float(r)
        angle = np.arctan2(dy, dx)

        bgr = np.zeros((size, size, 3), dtype=np.float32)
        alpha = np.zeros((size, size), dtype=np.float32)

        # Yumuşak 3B alt gölge
        shadow_dist = np.sqrt((dx - 6) ** 2 + (dy - 8) ** 2) / float(r)
        shadow_mask = np.clip((1.12 - shadow_dist) * 4.0, 0.0, 1.0) * (norm_r > 0.98)
        alpha += shadow_mask * 0.45

        inside = norm_r <= 1.0

        if kind == "cymbal":
            sheen = 0.5 + 0.35 * np.cos(2.0 * (angle + 0.6)) + 0.15 * np.cos(4.0 * angle)
            grooves = 0.94 + 0.06 * np.sin(norm_r * 55.0)
            bell = np.exp(-((norm_r / 0.24) ** 2) * 2.5) * 0.35
            edge_shade = 1.0 - 0.25 * (norm_r ** 3)
            intensity = np.clip((0.55 + 0.45 * sheen) * grooves * edge_shade + bell, 0.2, 1.35)

            base_b, base_g, base_r = (95.0, 240.0, 160.0) if is_hit else (55.0, 175.0, 235.0)
            bgr[..., 0][inside] = np.clip(base_b * intensity[inside], 0, 255)
            bgr[..., 1][inside] = np.clip(base_g * intensity[inside], 0, 255)
            bgr[..., 2][inside] = np.clip(base_r * intensity[inside], 0, 255)
            bgr[norm_r <= 0.055] = (25, 25, 30)
        else:
            in_skin = norm_r <= 0.87
            in_rim = (norm_r > 0.87) & (norm_r <= 1.0)

            light_3d = 1.08 - 0.28 * (norm_r ** 1.8) - 0.08 * ((dx + dy) / float(r))
            skin_grain = 0.98 + 0.02 * np.cos(norm_r * 30.0)

            if is_hit:
                skin_b, skin_g, skin_r = 110.0, 245.0, 140.0
            elif kind == "kick":
                skin_b, skin_g, skin_r = 85.0, 70.0, 125.0
            elif kind == "tom":
                skin_b, skin_g, skin_r = 165.0, 115.0, 75.0
            else:  # snare
                skin_b, skin_g, skin_r = 220.0, 228.0, 235.0

            shade = light_3d * skin_grain
            bgr[..., 0][in_skin] = np.clip(skin_b * shade[in_skin], 0, 255)
            bgr[..., 1][in_skin] = np.clip(skin_g * shade[in_skin], 0, 255)
            bgr[..., 2][in_skin] = np.clip(skin_r * shade[in_skin], 0, 255)

            if kind in ("kick", "tom"):
                sub_ring = (norm_r > 0.44) & (norm_r < 0.48)
                bgr[sub_ring] = (80, 255, 180) if is_hit else (200, 205, 215)

            rim_pos = (norm_r - 0.87) / 0.13
            chrome = 0.55 + 0.35 * np.sin(rim_pos * np.pi) + 0.25 * np.cos(2.0 * (angle + 0.8))
            rc_b, rc_g, rc_r = (100, 255, 140) if is_hit else (210, 205, 200)
            bgr[..., 0][in_rim] = np.clip(rc_b * chrome[in_rim], 0, 255)
            bgr[..., 1][in_rim] = np.clip(rc_g * chrome[in_rim], 0, 255)
            bgr[..., 2][in_rim] = np.clip(rc_r * chrome[in_rim], 0, 255)

        edge_aa = np.clip((1.01 - norm_r) * 35.0, 0.0, 1.0)
        alpha[inside] = edge_aa[inside] * (0.90 if is_hit else 0.80)

        sprite_u8 = bgr.astype(np.uint8)
        if kind != "cymbal":
            for deg in range(0, 360, 45):
                rad = np.deg2rad(deg)
                lx = int(center + (r * 0.935) * np.cos(rad))
                ly = int(center + (r * 0.935) * np.sin(rad))
                cv2.circle(sprite_u8, (lx, ly), 5, (55, 55, 65), -1, cv2.LINE_AA)
                cv2.circle(sprite_u8, (lx - 1, ly - 1), 3, (235, 235, 245), -1, cv2.LINE_AA)

        alpha_3c = alpha[..., None]
        self._sprite_cache[key] = (sprite_u8, alpha_3c)
        return sprite_u8, alpha_3c

    def _blend_sprite(self, frame: np.ndarray, p: dict, is_hit: bool):
        """3B davul/zil dokusunu ekrana yerleştirir."""
        sprite, alpha = self._build_sprite(p["kind"], p["r"], is_hit)
        sh, sw, _ = sprite.shape
        x1, y1 = p["cx"] - sw // 2, p["cy"] - sh // 2
        x2, y2 = x1 + sw, y1 + sh

        h, w, _ = frame.shape
        if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
            return

        roi = frame[y1:y2, x1:x2].astype(np.float32)
        frame[y1:y2, x1:x2] = (sprite.astype(np.float32) * alpha + roi * (1.0 - alpha)).astype(
            np.uint8
        )

        cx, cy, r = p["cx"], p["cy"], p["r"]
        lbl_size = cv2.getTextSize(p["label"], cv2.FONT_HERSHEY_DUPLEX, 0.65, 2)[0]
        tx = cx - lbl_size[0] // 2
        ty = cy + int(r * 0.45) if p["kind"] == "cymbal" else cy - 4

        is_dark = p["kind"] in ("kick", "tom")
        text_color = (245, 245, 250) if is_dark else (30, 30, 40)
        shadow_color = (15, 15, 20) if is_dark else (240, 240, 245)

        cv2.putText(frame, p["label"], (tx + 1, ty + 1), cv2.FONT_HERSHEY_DUPLEX, 0.65, shadow_color, 2, cv2.LINE_AA)
        cv2.putText(frame, p["label"], (tx, ty), cv2.FONT_HERSHEY_DUPLEX, 0.65, text_color, 2, cv2.LINE_AA)

        sub_size = cv2.getTextSize(p["sub"], cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0]
        cv2.putText(
            frame, p["sub"], (cx - sub_size[0] // 2, ty + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, text_color, 1, cv2.LINE_AA
        )

    def _draw_drumsticks_and_trails(self, frame: np.ndarray, fingers: list[dict]):
        """
        Avuç İçi (Landmark 9) -> İşaret Parmağı Ucu (Landmark 8) vektörüyle ileri uzanan
        Ahşap/Metalik Sanal Baget (Virtual Drumsticks) ve hareket izi (Motion Trail) çizer.
        """
        for finger in fingers:
            fx, fy = finger["x"], finger["y"]
            palm_x = finger.get("palm_x", fx)
            palm_y = finger.get("palm_y", fy + 70)
            stick_x = finger.get("stick_x", fx)
            stick_y = finger.get("stick_y", fy)
            trail = finger.get("trail", [])

            # 1. Baget Ucu Hareket Kuyruğu (Comet / Motion Trail)
            if len(trail) >= 2:
                for i in range(1, len(trail)):
                    ratio = i / float(len(trail))
                    thickness = max(2, int(9 * ratio))
                    # Altın/kehribar tonundan parlak beyaza geçişli baget izi
                    color = (int(90 + 140 * ratio), int(175 + 75 * ratio), 255)
                    cv2.line(frame, trail[i - 1], trail[i], color, thickness, cv2.LINE_AA)

            # 2. Vektörel Ahşap + Metalik Baget Gövdesi (Avuç İçi P9 -> Baget Ucu P_tip)
            # Dış koyu kontur / gölge katmanı
            cv2.line(frame, (palm_x, palm_y), (stick_x, stick_y), (25, 30, 40), 13, cv2.LINE_AA)
            # Cilalı sıcak ahşap (Ceviz/Meşe) ana gövde katmanı
            cv2.line(frame, (palm_x, palm_y), (stick_x, stick_y), (65, 135, 205), 8, cv2.LINE_AA)
            # Üst metalik/vernik parlama çizgisi (Specular Highlight)
            cv2.line(frame, (palm_x, palm_y), (stick_x, stick_y), (170, 220, 250), 2, cv2.LINE_AA)

            # Parmak ucundaki (Landmark 8) metalik tutuş bileziği (Ferrule)
            cv2.circle(frame, (fx, fy), 6, (190, 200, 210), -1, cv2.LINE_AA)
            cv2.circle(frame, (fx, fy), 7, (50, 55, 65), 1, cv2.LINE_AA)

            # 3. İleri Uzatılmış Baget Topuzu (Stick Tip - Temas Noktası)
            cv2.circle(frame, (stick_x, stick_y), 14, (60, 180, 245), 2, cv2.LINE_AA)   # Dış ışık halesi
            cv2.circle(frame, (stick_x, stick_y), 9, (140, 225, 255), -1, cv2.LINE_AA)  # Sedefli/altın topuz
            cv2.circle(frame, (stick_x, stick_y), 4, (255, 255, 255), -1, cv2.LINE_AA)  # Parlak merkez çekirdek

    def _draw_impact_effects(self, frame: np.ndarray, now: float):
        """Vuruş noktasında anlık Işık Patlaması (Flash FX) ve yayılan Şok Dalgası (Ripple) çizer."""
        active = []
        for fx in self.impact_effects:
            elapsed = now - fx["start_t"]
            duration = fx["duration"]
            if elapsed >= duration:
                continue

            progress = elapsed / duration
            cx, cy = fx["x"], fx["y"]
            vol = fx["vol"]

            # A) Flash FX: İlk 0.12 saniyede temas noktasında parlak ışık patlaması
            if elapsed < 0.12:
                flash_ratio = 1.0 - (elapsed / 0.12)
                flash_r = int((18 + 26 * vol) * flash_ratio)
                if flash_r > 2:
                    overlay = frame.copy()
                    cv2.circle(overlay, (cx, cy), flash_r, (140, 240, 255), -1, cv2.LINE_AA)
                    cv2.circle(overlay, (cx, cy), max(2, flash_r // 2), (255, 255, 255), -1, cv2.LINE_AA)
                    alpha = 0.75 * flash_ratio
                    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

            # B) Ripple Effect: Temas noktasından dışarı doğru büyüyüp sönümlenen şok halkası
            cur_r = int(fx["start_r"] + (fx["max_r"] - fx["start_r"]) * progress)
            ring_thick = max(1, int(fx["thickness"] * (1.0 - 0.65 * progress)))
            ring_alpha = max(0.10, (1.0 - progress) * 0.70)

            ring_overlay = frame.copy()
            cv2.circle(ring_overlay, (cx, cy), cur_r, fx["color"], ring_thick, cv2.LINE_AA)
            cv2.addWeighted(ring_overlay, ring_alpha, frame, 1.0 - ring_alpha, 0, frame)

            active.append(fx)
        self.impact_effects = active

    def update_and_draw(self, frame: np.ndarray, fingers: list[dict]):
        """
        Çizim katmanlarını şu sırayla işler:
        Arka Plan -> Enstrüman Kaplamaları -> Sanal Bagetler -> Efektler -> HUD Paneli
        """
        h, w, _ = frame.shape
        now = time.perf_counter()

        pieces = self._get_kit_pieces(w, h)
        pressed_names = set()
        current_hands = set()

        # Baget Ucu (stick_x, stick_y) ile Çakışma Tespiti, Dinamik Ses (v_y) ve Debouncing
        for finger in fingers:
            hand_id = finger["hand"]
            sx = finger.get("stick_x", finger["x"])
            sy = finger.get("stick_y", finger["y"])
            vy = finger.get("stick_vy", finger.get("vy", 0.0))
            current_hands.add(hand_id)

            hit_piece = None
            for p in pieces:
                # Öklid mesafesi ile baget ucunun dairesel davul/zil alanında olup olmadığını kontrol et
                if np.hypot(sx - p["cx"], sy - p["cy"]) <= p["r"]:
                    hit_piece = p
                    break

            hit_name = hit_piece["name"] if hit_piece else None
            prev_name = self.active_pads.get(hand_id)

            if hit_name is not None:
                pressed_names.add(hit_name)
                # Sadece baget ucu davula ilk girdiğinde tetikle (Debouncing / Durum Kilidi)
                if hit_name != prev_name:
                    # Dikey vuruş hızını (|v_y|) [%30 - %100] dinamik ses seviyesine ölçekle
                    speed = max(0.0, abs(vy))
                    volume = float(np.interp(speed, [80.0, 1100.0], [0.30, 1.0]))

                    self.sound_engine.play_drum(hit_name, volume=volume)
                    self.last_played = f"{hit_piece['label']} ({hit_piece['sub']})"
                    self.last_vy = speed
                    self.last_volume = volume

                    # Vuruş şiddetine göre şok dalgası rengi
                    fx_color = (100, 240, 255) if volume < 0.7 else (60, 175, 255)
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

        # -------------------------------------------------------------------------
        # KATMAN 1: ARKA PLAN KATMANI (Background Engine: Dark Overlay AR / Dark Studio)
        # -------------------------------------------------------------------------
        self.bg_engine.apply(frame)

        # -------------------------------------------------------------------------
        # KATMAN 2: ENSTRÜMAN KAPLAMALARI (3B Krom Drum Rack + 6 Parçalı 3B Davul/Zil)
        # -------------------------------------------------------------------------
        self._draw_drum_rack(frame, pieces)
        for p in pieces:
            self._blend_sprite(frame, p, p["name"] in pressed_names)

        # -------------------------------------------------------------------------
        # KATMAN 3: SANAL BAGETLER (Vektörel Ahşap/Metalik Bagetler ve Motion Trail)
        # -------------------------------------------------------------------------
        self._draw_drumsticks_and_trails(frame, fingers)

        # -------------------------------------------------------------------------
        # KATMAN 4: EFEKTLER (Temas Noktasında Flash FX ve Ripple Şok Dalgası)
        # -------------------------------------------------------------------------
        self._draw_impact_effects(frame, now)

        # -------------------------------------------------------------------------
        # KATMAN 5: HUD PANELİ (Üst Bilgi Barı ve Alt Canlı Telemetri Paneli)
        # -------------------------------------------------------------------------
        hud_y1 = int(h * 0.84)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, int(h * 0.10)), (18, 20, 28), -1)
        cv2.rectangle(overlay, (int(w * 0.06), hud_y1), (int(w * 0.94), h - 18), (18, 20, 28), -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

        cv2.putText(
            frame,
            "AIR STUDIO  |  DRUM MODE",
            (int(w * 0.06), int(h * 0.065)),
            cv2.FONT_HERSHEY_DUPLEX,
            0.85,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Sağ üstte aktif arka plan modu ve geçiş kısayolu ('B' tuşu)
        bg_text = f"[B] Arka Plan: {self.bg_engine.current_mode}"
        cv2.putText(
            frame,
            bg_text,
            (int(w * 0.62), int(h * 0.065)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (120, 220, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.rectangle(frame, (int(w * 0.06), hud_y1), (int(w * 0.94), h - 18), (80, 190, 255), 2)
        cv2.putText(
            frame,
            f"Calinan: {self.last_played}  |  Dikey Hiz (v_y): {self.last_vy:.0f} px/s",
            (int(w * 0.08), hud_y1 + 36),
            cv2.FONT_HERSHEY_DUPLEX,
            0.65,
            (100, 255, 180),
            2,
            cv2.LINE_AA,
        )

        # Dinamik Ses Şiddeti (% Volume) Metni ve Görsel Çubuğu
        vol_pct = int(self.last_volume * 100)
        cv2.putText(
            frame,
            f"Ses Siddeti (Velocity): %{vol_pct}",
            (int(w * 0.08), hud_y1 + 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (230, 230, 230),
            2,
            cv2.LINE_AA,
        )

        bar_x1, bar_x2 = int(w * 0.36), int(w * 0.68)
        bar_y1, bar_y2 = hud_y1 + 53, hud_y1 + 76
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (55, 60, 75), -1)
        fill_w = int((bar_x2 - bar_x1) * self.last_volume)
        if fill_w > 0:
            bar_color = (60, 230, 120) if self.last_volume < 0.7 else (40, 140, 255)
            cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y2), bar_color, -1)
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (180, 190, 205), 1)

        lock_status = ", ".join([f"{k}:{v}" for k, v in self.active_pads.items() if v]) or "Serbest"
        cv2.putText(
            frame,
            f"Kilit: {lock_status}",
            (int(w * 0.71), hud_y1 + 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (200, 210, 220),
            2,
            cv2.LINE_AA,
        )


if __name__ == "__main__":
    from hand_tracker import HandTracker
    from sound_engine import SoundEngine

    print("Davul Modu başlatılıyor... Arka plan değiştirmek için 'B', çıkmak için 'Q' tuşuna basın.")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    tracker = HandTracker()
    sound = SoundEngine()
    bg = BackgroundEngine(overlay_darkness=0.65)
    drum = DrumMode(sound, bg_engine=bg)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        # MediaPipe el analizini karartmadan ÖNCE ham görüntüde yap
        fingers = tracker.process_frame(frame, draw_landmarks=False)
        drum.update_and_draw(frame, fingers)

        cv2.imshow("Air Studio - Davul Modu Testi (B: Arka Plan | Q: Cikis)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key in (ord("b"), ord("B")):
            new_mode = bg.toggle_mode()
            print(f"Arka plan modu değiştirildi -> {new_mode}")

    cap.release()
    cv2.destroyAllWindows()
