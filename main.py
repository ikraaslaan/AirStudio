import time
import cv2
from background_engine import BackgroundEngine
from darbuka_mode import DarbukaMode
from drum_mode import DrumMode
from hand_tracker import HandTracker
from piano_mode import PianoMode
from sound_engine import SoundEngine
from ui_helper import draw_rounded_panel, draw_text_tr, open_camera


class AirStudioApp:
    """
    Air Studio Ana Uygulama Yöneticisi (Orchestrator).
    Tüm bağımsız modülleri (Ses, El Takibi, Arka Plan, Piyano, Davul, Darbuka)
    tek bir temiz döngüde birleştirir ve temassız/klavyeli mod geçişini yönetir.
    """

    MODE_COOLDOWN = 0.85  # Parmağın mod butonunda yanlışlıkla üst üste geçiş yapmasını önler (sn)

    def __init__(self):
        # 1. Ortak çekirdek motorları bir kez başlat (bellek ve işlemci verimliliği)
        self.sound = SoundEngine()
        self.tracker = HandTracker(max_hands=2, window_size=4)
        self.bg_engine = BackgroundEngine(overlay_darkness=0.65)

        # 2. Üç bağımsız enstrüman modülünü ortak motorlara bağla
        self.modes = [
            ("PİYANO",  PianoMode(self.sound, self.bg_engine)),
            ("DAVUL",   DrumMode(self.sound, self.bg_engine)),
            ("DARBUKA", DarbukaMode(self.sound, self.bg_engine)),
        ]
        self.current_idx = 0
        self.last_switch_time = 0.0

    def switch_mode(self, new_idx: int):
        """Mevcut modun durum kilitlerini temizleyip hedef enstrüman moduna geçer."""
        new_idx %= len(self.modes)
        if new_idx != self.current_idx:
            self.modes[self.current_idx][1].reset()
            self.current_idx = new_idx
            self.last_switch_time = time.perf_counter()

    def _get_tab_rects(self, w: int) -> list[tuple[int, int, int, int, str]]:
        """Üst ortadaki [PİYANO | DAVUL | DARBUKA] cam butonlarının koordinatlarını hesaplar."""
        tab_w, tab_h, gap = 122, 46, 10
        total_w = len(self.modes) * tab_w + (len(self.modes) - 1) * gap
        start_x = (w - total_w) // 2
        y1, y2 = 22, 22 + tab_h

        rects = []
        for idx, (label, _) in enumerate(self.modes):
            x1 = start_x + idx * (tab_w + gap)
            rects.append((x1, y1, x1 + tab_w, y2, label))
        return rects

    def _check_touch_switch(self, fingers: list[dict], tabs: list[tuple], now: float):
        """İşaret parmağı ucu üstteki bir enstrüman butonuna dokunursa temassız mod değiştirir."""
        if (now - self.last_switch_time) < self.MODE_COOLDOWN:
            return
        for finger in fingers:
            fx, fy = finger["x"], finger["y"]
            for idx, (x1, y1, x2, y2, _) in enumerate(tabs):
                if x1 <= fx <= x2 and y1 <= fy <= y2 and idx != self.current_idx:
                    self.switch_mode(idx)
                    return

    def _draw_top_selector(self, frame, tabs: list[tuple], fps: float):
        """Üst ortada [PİYANO | DAVUL | DARBUKA] seçici barını ve canlı FPS değerini çizer."""
        # Seçici kapsayıcı cam panel
        pad = 8
        draw_rounded_panel(
            frame,
            tabs[0][0] - pad,
            tabs[0][1] - pad,
            tabs[-1][2] + pad,
            tabs[-1][3] + pad,
            radius=18,
            fill_color=(16, 18, 26),
            alpha=0.86,
        )

        # Her enstrüman sekmesi (Aktif sekme Sıcak Altın renginde parlar)
        for idx, (x1, y1, x2, y2, label) in enumerate(tabs):
            is_active = idx == self.current_idx
            fill = (95, 195, 245) if is_active else (32, 36, 48)
            txt_color = (18, 20, 26) if is_active else (205, 212, 225)
            draw_rounded_panel(
                frame, x1, y1, x2, y2, radius=13, fill_color=fill, alpha=0.95, border_color=None
            )
            draw_text_tr(frame, label, (x1 + x2) // 2, (y1 + y2) // 2, size=14, color=txt_color, bold=True, align="center")

        # Kısayol ve FPS bilgisini seçici barın hemen altında zarifçe göster
        cx = (tabs[0][0] + tabs[-1][2]) // 2
        draw_text_tr(
            frame,
            f"[1-3 / M] Mod  •  [B] Arka Plan  •  [Q] Çıkış  •  {fps:.0f} FPS",
            cx,
            tabs[0][3] + 22,
            size=11,
            color=(145, 155, 175),
            bold=False,
            align="center",
        )

    def run(self):
        """Kamerayı başlatır ve Air Studio canlı etkileşim döngüsünü yürütür."""
        print("Air Studio başlatılıyor...")
        print("Kısayollar -> [1] Piyano | [2] Davul | [3] Darbuka | [M] Sonraki Mod | [B] Arka Plan | [F] Piyano Parmak | [Q] Çıkış")

        cap = open_camera(1280, 720)
        if not cap.isOpened():
            print("Hata: Web kamerası açılamadı!")
            return

        prev_t = time.perf_counter()
        fps = 30.0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            now = time.perf_counter()
            dt = max(1e-4, now - prev_t)
            prev_t = now
            fps = 0.85 * fps + 0.15 * (1.0 / dt)  # Yumuşatılmış anlık FPS

            # 1. Ayna görüntüsü al ve ham karede MediaPipe el analizini yap
            frame = cv2.flip(frame, 1)
            cam_preview = frame.copy()
            fingers = self.tracker.process_frame(frame, draw_landmarks=False)

            # 2. Temassız mod değiştirme butonlarını kontrol et
            tabs = self._get_tab_rects(frame.shape[1])
            self._check_touch_switch(fingers, tabs, now)

            # 3. Aktif enstrüman modülünü güncelle ve ekrana çiz
            _, active_mode = self.modes[self.current_idx]
            active_mode.update_and_draw(frame, fingers, cam_preview=cam_preview)

            # 4. Üst mod seçici barını en üste çiz
            self._draw_top_selector(frame, tabs, fps)

            cv2.imshow("Air Studio  |  Temassiz Sanal Muzik Studyosu", frame)

            # 5. Klavye kısayollarını dinle
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord("1"):
                self.switch_mode(0)
            elif key == ord("2"):
                self.switch_mode(1)
            elif key == ord("3"):
                self.switch_mode(2)
            elif key in (ord("m"), ord("M"), 32):  # M veya SPACE
                self.switch_mode(self.current_idx + 1)
            elif key in (ord("b"), ord("B")):
                self.bg_engine.toggle_mode()
            elif key in (ord("f"), ord("F")) and isinstance(active_mode, PianoMode):
                active_mode.toggle_finger_mode()

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    AirStudioApp().run()
