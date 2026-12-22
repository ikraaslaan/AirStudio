"""
harp_mode.py - Sanal 3B Konser Arpı Enstrüman Modülü
----------------------------------------------------
8 dikey altın telden (1 oktav: DO - DO') oluşan 3B konser arpı sahnesini yönetir.
Diğer modüllerden farklı olan temel görüntü işleme mekaniği:
- Çizgi Kesişimi (Line-Crossing / Yörünge Takibi): Alan içine girmek yerine,
  parmağın iki ardışık kare arasındaki yatay hareketinin (prev_x -> curr_x)
  bir teli kesip geçmesi algılanır. Hızlı süpürmelerde (arpej) hiçbir tel atlanmaz.
- Yatay hız (v_x) ses şiddetini ve telin fiziksel sinüs dalgası titreşimini belirler.
"""

import os
import time
from collections import deque
import cv2
import numpy as np
from background_engine import BackgroundEngine
from ui_helper import draw_camera_circle, draw_rounded_panel, draw_text_tr, open_camera


class HarpMode:
    """
    3B Stüdyo Konser Arpı Modülü.
    Çizim sırası:
    1. Arka Plan & 3B Abanoz/Altın Arp Çerçevesi (assets/images/harp_stage.png)
    2. 8 Dikey Altın Tel (Çekilen Teller Fiziksel Sinüs Dalgası Olarak Titreşir) & Nota Etiketleri
    3. Tek Geçişli Altın Tel Parlaması ve Temas Kıvılcımı
    4. Sıcak Altın Parmak İmleçleri ve Süpürme İzi
    5. Modern HUD Paneli ve Sağ Üst Yuvarlak El Takibi Dairesi
    """

    STAGE_IMAGE_PATH = os.path.join("assets", "images", "harp_stage.png")

    # 3B arp çerçevesindeki 8 pim çiftine birebir hizalı geniş ekran tel tanımları:
    # (ses_anahtari, etiket, nota, frekans, x_oran, y_ust_pim_oran, y_alt_pim_oran)
    STRING_DEFS = [
        ("Harp_C4", "DO",  "C4", "262 Hz", 0.2837, 0.3042, 0.7931),
        ("Harp_D4", "RE",  "D4", "294 Hz", 0.3453, 0.2972, 0.7931),
        ("Harp_E4", "Mİ",  "E4", "330 Hz", 0.4069, 0.2931, 0.7931),
        ("Harp_F4", "FA",  "F4", "349 Hz", 0.4685, 0.2903, 0.7931),
        ("Harp_G4", "SOL", "G4", "392 Hz", 0.5302, 0.2889, 0.7931),
        ("Harp_A4", "LA",  "A4", "440 Hz", 0.5918, 0.2931, 0.7931),
        ("Harp_B4", "Sİ",  "B4", "494 Hz", 0.6534, 0.2972, 0.7931),
        ("Harp_C5", "DO'", "C5", "523 Hz", 0.7150, 0.3056, 0.7931),
    ]

    # Aynı elin aynı tel üzerinde mikro titreme yüzünden çift çalmasını önler (saniye)
    PLUCK_COOLDOWN = 0.14
    VIBRATION_DURATION = 0.95  # Çekilen telin ekranda titreşme süresi (saniye)

    def __init__(self, sound_engine, bg_engine: BackgroundEngine | None = None):
        self.sound_engine = sound_engine
        self.bg_engine = bg_engine if bg_engine is not None else BackgroundEngine()
        # Çizgi kesişimi hesabı için her elin bir önceki karedeki (x, y, zaman) kaydı
        self.prev_pos = {}
        # Her (el, tel) çiftinin son çekilme zamanı (titreşim kaynaklı çift tetikleme koruması)
        self.last_pluck_time = {}
        # Aktif titreşen tellerin genlik ve başlangıç zamanı bilgileri
        self.string_vib = {}
        # Kısa temas halkaları, yukarı süzülen altın parıltılar ve parmak süpürme izi
        self.sparks = []
        self.particles = []
        self.trails = {}
        self.last_played = "Tel bekleniyor..."
        self.last_vx = 0.0
        self.last_volume = 0.0
        self._stage_cache = {}
        self._stage_raw = self._load_stage_image()
        # Duran dalga tel zarfını her karede değil açılışta bir kez hesapla (optimizasyon)
        self._u_vals = np.linspace(0.0, 1.0, 26)
        self._wave_env = np.sin(np.pi * self._u_vals)

    def _load_stage_image(self) -> np.ndarray | None:
        """3B arp çerçeve görselini Türkçe dosya yollarıyla uyumlu biçimde diskten yükler."""
        if os.path.exists(self.STAGE_IMAGE_PATH):
            data = np.fromfile(self.STAGE_IMAGE_PATH, dtype=np.uint8)
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        return None

    def _get_stage_canvas(self, w: int, h: int) -> np.ndarray | None:
        """Arp görselini ekran çözünürlüğüne bir kez ölçekleyip önbellekten döndürür."""
        if self._stage_raw is None:
            return None
        key = (w, h)
        if key not in self._stage_cache:
            self._stage_cache[key] = cv2.resize(self._stage_raw, (w, h), interpolation=cv2.INTER_AREA)
        return self._stage_cache[key]

    def reset(self):
        """Mod geçişlerinde önceki konumları, tel titreşimlerini ve efektleri temizler."""
        self.prev_pos.clear()
        self.last_pluck_time.clear()
        self.string_vib.clear()
        self.sparks.clear()
        self.particles.clear()
        self.trails.clear()

    def _get_strings(self, w: int, h: int) -> list[dict]:
        """Oransal tel pim koordinatlarını mevcut ekranın (w, h) piksel konumlarına çevirir."""
        return [
            {
                "sound": sound,
                "label": label,
                "note": note,
                "freq": freq,
                "x": int(rx * w),
                "y1": int(ry1 * h),
                "y2": int(ry2 * h),
            }
            for sound, label, note, freq, rx, ry1, ry2 in self.STRING_DEFS
        ]

    def _draw_strings_and_fx(self, frame: np.ndarray, strings: list[dict], now: float):
        """
        8 dikey altın teli çizer:
        - Sakin teller üst ve alt pimler arasında düz, şampanya-altın parlaklığında durur.
        - Çekilen teller iki ucu sabit (duran dalga) sinüs eğrisi olarak fiziksel biçimde titreşir.
        """
        # Aktif titreşim/efekt yoksa boş katman ayırma (bellek ve FPS optimizasyonu)
        needs_fx = bool(self.string_vib or self.sparks or self.particles)
        fx_layer = np.zeros_like(frame) if needs_fx else None
        has_fx = False
        u_vals = self._u_vals
        envelope = self._wave_env

        for idx, s in enumerate(strings):
            sx, y1, y2 = s["x"], s["y1"], s["y2"]
            # Kalın teller (sol/bas) hafifçe daha kalın, ince teller (sağ/tiz) daha zarif
            base_thick = 3 if idx < 3 else 2

            vib = self.string_vib.get(s["sound"])
            is_vibrating = False
            if vib is not None:
                elapsed = now - vib["start_t"]
                if 0.0 <= elapsed < self.VIBRATION_DURATION:
                    is_vibrating = True
                    fade = float(np.exp(-3.8 * elapsed))
                    # 15 Hz görsel salınım + üstel sönümleme
                    wave = vib["amp"] * fade * np.sin(2.0 * np.pi * 15.0 * elapsed) * vib["dir"]
                    ys = (y1 + (y2 - y1) * u_vals).astype(np.int32)
                    xs = (sx + envelope * wave).astype(np.int32)
                    pts = np.column_stack((xs, ys)).reshape((-1, 1, 2))

                    # Altın ışık halası, pim parlaması ve kaide yansıması (tek toplamsal katmanda)
                    glow_c = tuple(int(c * fade * 0.78) for c in (85, 175, 235))
                    cv2.polylines(fx_layer, [pts], False, glow_c, base_thick + 4, cv2.LINE_AA)
                    # Üst akort pimi ve alt köprü pimi altın parlaması
                    peg_c = tuple(int(c * fade) for c in (105, 205, 252))
                    cv2.circle(fx_layer, (sx, y1 - 4), int(9 + 5 * fade), peg_c, -1, cv2.LINE_AA)
                    cv2.circle(fx_layer, (sx, y2 + 4), int(9 + 5 * fade), peg_c, -1, cv2.LINE_AA)
                    # Alt abanoz kaide üzerinde yumuşak altın ışık yansıması
                    refl_c = tuple(int(c * fade * 0.40) for c in (85, 175, 235))
                    cv2.ellipse(fx_layer, (sx, y2 + 52), (28, 12), 0, 0, 360, refl_c, -1, cv2.LINE_AA)
                    has_fx = True

                    # Parlak titreşen tel gövdesi
                    cv2.polylines(frame, [pts], False, (130, 215, 250), base_thick, cv2.LINE_AA)
                    cv2.polylines(frame, [pts], False, (235, 248, 255), 1, cv2.LINE_AA)
                else:
                    self.string_vib.pop(s["sound"], None)

            if not is_vibrating:
                # Sakin durumda şampanya-altın tel + ince metalik parlama çizgisi
                cv2.line(frame, (sx, y1), (sx, y2), (75, 140, 185), base_thick, cv2.LINE_AA)
                cv2.line(frame, (sx, y1), (sx, y2), (145, 205, 238), 1, cv2.LINE_AA)

            # Alt koyu abanoz kaide üzerinde Türkçe nota ve frekans etiketleri
            txt_c = (120, 218, 255) if is_vibrating else (200, 208, 222)
            freq_c = (115, 195, 238) if is_vibrating else (120, 128, 145)
            draw_text_tr(frame, s["label"], sx, y2 + 46, size=14, color=txt_c, bold=True, align="center")
            draw_text_tr(frame, s["freq"], sx, y2 + 62, size=10, color=freq_c, bold=False, align="center")

        # Tel çekilme noktasındaki kısa altın temas halkaları
        active_sparks = []
        for sp in self.sparks:
            elapsed = now - sp["start_t"]
            if elapsed >= 0.28:
                continue
            has_fx = True
            progress = elapsed / 0.28
            fade = 1.0 - progress
            r = int(10 + 26 * sp["vol"] * progress)
            cv2.circle(
                fx_layer,
                (sp["x"], sp["y"]),
                r,
                tuple(int(c * fade) for c in (110, 210, 255)),
                max(1, int(3 * fade)),
                cv2.LINE_AA,
            )
            if elapsed < 0.10:
                f_fade = 1.0 - elapsed / 0.10
                cv2.circle(
                    fx_layer,
                    (sp["x"], sp["y"]),
                    max(2, int(9 * f_fade)),
                    tuple(int(210 * f_fade) for _ in range(3)),
                    -1,
                    cv2.LINE_AA,
                )
            active_sparks.append(sp)
        self.sparks = active_sparks

        # Çekilen noktadan yukarı doğru süzülüp sönen minik altın parıltı tanecikleri
        active_particles = []
        for pt in self.particles:
            elapsed = now - pt["start_t"]
            if elapsed >= pt["dur"]:
                continue
            has_fx = True
            fade = 1.0 - (elapsed / pt["dur"])
            px = int(pt["x"] + pt["vx"] * elapsed)
            py = int(pt["y"] + pt["vy"] * elapsed)
            r = max(1, int(pt["r"] * fade))
            cv2.circle(fx_layer, (px, py), r + 1, tuple(int(c * fade * 0.7) for c in (95, 195, 245)), -1, cv2.LINE_AA)
            cv2.circle(fx_layer, (px, py), r, tuple(int(255 * fade) for _ in range(3)), -1, cv2.LINE_AA)
            active_particles.append(pt)
        self.particles = active_particles

        if has_fx and fx_layer is not None:
            cv2.add(frame, fx_layer, dst=frame)

    def _draw_cursors(self, frame: np.ndarray, fingers: list[dict]):
        """Parmak ucunun arkasında altın süpürme izi (trail) ve Sıcak Altın imleç çizer."""
        for finger in fingers:
            hand_id = finger["hand"]
            fx, fy = finger["x"], finger["y"]

            # Son 8 kareden incelerek kaybolan zarif altın süpürme kuyruğu
            trail = list(self.trails.get(hand_id, ()))
            if len(trail) >= 2:
                for i in range(1, len(trail)):
                    ratio = i / float(len(trail))
                    thick = max(1, int(6 * ratio))
                    col = (int(70 + 110 * ratio), int(145 + 85 * ratio), int(195 + 60 * ratio))
                    cv2.line(frame, trail[i - 1], trail[i], col, thick, cv2.LINE_AA)

            cv2.circle(frame, (fx, fy), 16, (95, 195, 245), 2, cv2.LINE_AA)
            cv2.circle(frame, (fx, fy), 8, (130, 218, 252), -1, cv2.LINE_AA)
            cv2.circle(frame, (fx, fy), 3, (255, 255, 255), -1, cv2.LINE_AA)

    def update_and_draw(
        self,
        frame: np.ndarray,
        fingers: list[dict],
        cam_preview: np.ndarray | None = None,
    ):
        """
        Her karede parmak yörüngesinin 8 dikey telle kesişimini (Line-Crossing)
        hesaplar, Karplus-Strong arp sesini çalar ve 3B sahneyi 5 katmanda çizer.
        """
        h, w, _ = frame.shape
        now = time.perf_counter()
        strings = self._get_strings(w, h)
        current_hands = set()

        # YATAY ÇİZGİ KESİŞİMİ (Line-Segment Crossing) VE YATAY HIZ (v_x) HESABI
        for finger in fingers:
            hand_id = finger["hand"]
            fx, fy = finger["x"], finger["y"]
            current_hands.add(hand_id)

            prev = self.prev_pos.get(hand_id)
            if prev is not None:
                px, py, pt = prev
                dt = max(1e-3, now - pt)
                dx = fx - px
                vx = abs(dx) / dt  # Yatay süpürme hızı (px/s)

                for s in strings:
                    sx, y1, y2 = s["x"], s["y1"], s["y2"]
                    # Parmak en azından bir karede telin dikey aralığı içindeyse kontrol et
                    in_y_band = (y1 <= fy <= y2) or (y1 <= py <= y2)
                    if not in_y_band:
                        continue

                    # İşaret değişimi kontrolü: önceki konum telin bir yanında, şimdiki diğer yanında mı?
                    crossed = (px < sx <= fx) or (px > sx >= fx)
                    if not crossed:
                        continue

                    cd_key = (hand_id, s["sound"])
                    if (now - self.last_pluck_time.get(cd_key, 0.0)) < self.PLUCK_COOLDOWN:
                        continue

                    # Yatay süpürme hızını [90 - 1400 px/s] aralığından [%35 - %100] sese ölçekle
                    volume = float(np.interp(vx, [90.0, 1400.0], [0.35, 1.0]))
                    self.sound_engine.play_string(s["sound"], volume=volume)
                    self.last_pluck_time[cd_key] = now

                    pluck_y = int(np.clip((fy + py) // 2, y1 + 10, y2 - 10))
                    self.string_vib[s["sound"]] = {
                        "start_t": now,
                        "amp": 5.0 + 13.0 * volume,
                        "dir": 1.0 if dx >= 0 else -1.0,
                        "vol": volume,
                    }
                    self.sparks.append({"x": sx, "y": pluck_y, "start_t": now, "vol": volume})
                    # Temas noktasından yukarı süzülen 5 minik altın parıltı taneciği üret
                    for offset_x, vy_p, r_p in ((-28, -95, 3), (-12, -120, 4), (4, -105, 3), (18, -130, 4), (30, -85, 2)):
                        self.particles.append(
                            {
                                "x": sx,
                                "y": pluck_y,
                                "vx": offset_x + (18 if dx >= 0 else -18),
                                "vy": vy_p,
                                "r": r_p,
                                "start_t": now,
                                "dur": 0.55,
                            }
                        )
                    self.last_played = f"{s['label']} [{s['note']}]  •  {s['freq']}"
                    self.last_vx = vx
                    self.last_volume = volume

            self.prev_pos[hand_id] = (fx, fy, now)
            self.trails.setdefault(hand_id, deque(maxlen=8)).append((fx, fy))

        # Kameradan çıkan ellerin önceki konum ve iz kayıtlarını temizle
        for hid in list(self.prev_pos.keys()):
            if hid not in current_hands:
                del self.prev_pos[hid]
                self.trails.pop(hid, None)

        # KATMAN 1: ARKA PLAN + 3B ABANOZ & ALTIN ARP ÇERÇEVESİ
        stage_bg = self._get_stage_canvas(w, h)
        if stage_bg is not None:
            if self.bg_engine.current_mode == BackgroundEngine.MODE_DARK_STUDIO:
                frame[:] = stage_bg
            else:
                self.bg_engine.apply(frame)
                cv2.addWeighted(stage_bg, 0.74, frame, 0.42, 0, frame)
        else:
            self.bg_engine.apply(frame)

        # KATMAN 2 & 3: 8 DİKEY ALTIN TEL, FİZİKSEL TİTREŞİM VE KIVILCIMLAR
        self._draw_strings_and_fx(frame, strings, now)

        # KATMAN 4: SICAK ALTIN PARMAK İMLECİ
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

        # Alt bilgi çubuğu (son çalınan tel, yatay süpürme hızı v_x ve % şiddet barı)
        bar_h = 48
        by1, by2 = h - bar_h - 14, h - 14
        bx1, bx2 = int(w * 0.16), int(w * 0.84)
        draw_rounded_panel(frame, bx1, by1, bx2, by2, radius=18, fill_color=(16, 18, 26), alpha=0.84)

        mid_y = (by1 + by2) // 2
        draw_text_tr(frame, f"Çalınan Tel: {self.last_played}", bx1 + 22, mid_y, size=15, color=(240, 244, 252), bold=True)

        vol_pct = int(self.last_volume * 100)
        draw_text_tr(
            frame,
            f"Hız: {self.last_vx:.0f} px/s  |  Şiddet: %{vol_pct}",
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
    # Bu dosya tek başına çalıştırıldığında yalnızca Arp modunu test eder
    from hand_tracker import HandTracker
    from sound_engine import SoundEngine

    print("Arp Modu (3B Stüdyo + Çizgi Kesişimi) başlatılıyor... [B]: Arka Plan | [Q]: Çıkış")
    cap = open_camera(1280, 720)
    tracker = HandTracker()
    sound = SoundEngine()
    bg = BackgroundEngine(overlay_darkness=0.65)
    harp = HarpMode(sound, bg_engine=bg)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        cam_preview = frame.copy()
        fingers = tracker.process_frame(frame, draw_landmarks=False)
        harp.update_and_draw(frame, fingers, cam_preview=cam_preview)

        cv2.imshow("Air Studio - Arp Modu (B: Arka Plan | Q: Cikis)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key in (ord("b"), ord("B")):
            print(f"Arka plan değiştirildi -> {bg.toggle_mode()}")

    cap.release()
    cv2.destroyAllWindows()
