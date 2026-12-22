"""
main.py - Air Studio Ana Uygulama Dosyası (Orchestrator)
--------------------------------------------------------
Bu dosya projenin giriş noktasıdır. Ses motoru, el takipçisi, arka plan motoru
ve üç farklı enstrüman modülünü (Piyano, Davul, Darbuka) tek bir ana döngüde
birleştirir; hem temassız (el ile) hem de klavyeden mod geçişini yönetir.
"""

import time
import cv2
from background_engine import BackgroundEngine
from curtain_exit import CurtainExitController
from darbuka_mode import DarbukaMode
from drum_mode import DrumMode
from hand_tracker import HandTracker
from harp_mode import HarpMode
from mode_menu import RadialModeMenu
from piano_mode import PianoMode
from sound_engine import SoundEngine
from ui_helper import open_camera


class AirStudioApp:
    """
    Air Studio Ana Uygulama Yöneticisi.
    Ortak çekirdek motorları bir kez oluşturur ve tüm enstrüman modüllerine
    ortak olarak aktarır (bağımlılık enjeksiyonu / bellek verimliliği).
    """

    def __init__(self):
        # 1. Ortak çekirdek motorları yalnızca bir kez başlat:
        #    Böylece ses dosyaları RAM'e tekrar yüklenmez ve arka plan ayarı tüm modlarda ortak kalır.
        self.sound = SoundEngine()
        self.tracker = HandTracker(max_hands=2, window_size=4)
        self.bg_engine = BackgroundEngine(overlay_darkness=0.65)

        # 2. Bağımsız enstrüman modüllerini ortak motorlara bağlayarak listele
        self.modes = [
            ("PİYANO",  PianoMode(self.sound, self.bg_engine)),
            ("DAVUL",   DrumMode(self.sound, self.bg_engine)),
            ("DARBUKA", DarbukaMode(self.sound, self.bg_engine)),
            ("ARP",     HarpMode(self.sound, self.bg_engine)),
        ]
        self.current_idx = 0  # Varsayılan başlangıç modu: 0 -> Piyano

        # 3. Sağ üst kamera dairesi altındaki bekletme süreli ışıklı oval müzik menüsü
        self.menu = RadialModeMenu([label for label, _ in self.modes])

        # 4. Tüm modlarda gizli çalışan parmak şıklatma -> kırmızı perde kapanış yöneticisi
        self.curtain = CurtainExitController()

    def switch_mode(self, new_idx: int):
        """
        Mevcut enstrüman modunun kilitlerini ve efektlerini temizleyip hedef moda geçer.
        new_idx % len(self.modes) sayesinde liste sonundan tekrar başa döngüsel geçiş yapılır.
        """
        new_idx %= len(self.modes)
        if new_idx != self.current_idx:
            # Eski modda basılı kalmış tuş/ped kilitlerini sıfırla ki geri dönünce takılı kalmasın
            self.modes[self.current_idx][1].reset()
            self.current_idx = new_idx
        self.menu.close()

    def run(self):
        """
        Kamerayı 1280x720 HD olarak açar ve Air Studio gerçek zamanlı döngüsünü çalıştırır.
        Her karede sırasıyla: Görüntü Al -> Aynala -> El Analizi -> Mod Kontrolü -> Çizim -> Klavye.
        """
        print("Air Studio başlatılıyor...")
        print("Kısayollar -> [1-4/M] Mod | [B] Arka Plan | [F] Piyano Parmak | [P / Parmak Şıklatma] Perde Çıkış | [Q] Hızlı Çıkış")

        # Kamerayı Windows MSMF sürücüsüyle HD çözünürlükte aç
        cap = open_camera(1280, 720)
        if not cap.isOpened():
            print("Hata: Web kamerası açılamadı!")
            return

        prev_t = time.perf_counter()
        fps = 30.0  # Başlangıç FPS tahmini (üstel hareketli ortalama ile güncellenir)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # İki kare arasındaki süreyi ölçerek yumuşatılmış canlı FPS hesapla
            now = time.perf_counter()
            dt = max(1e-4, now - prev_t)  # Sıfıra bölme hatasını önlemek için alt sınır
            prev_t = now
            fps = 0.85 * fps + 0.15 * (1.0 / dt)

            # 1. Ayna görüntüsü al (sağ el ekranda sağda görünsün) ve el analizini
            #    arka plan karartılmadan ÖNCE ham aydınlık kamera karesi üzerinde yap
            frame = cv2.flip(frame, 1)
            cam_preview = frame.copy()  # Sağ üstteki yuvarlak önizleme dairesi için ham kopya
            fingers = self.tracker.process_frame(frame, draw_landmarks=False)

            # 2. Parmak şıklatma kontrolü: şıklatıldığında perde kapanır, bitince çıkış yapılır
            if self.curtain.update(fingers, now):
                break

            # 3. Perde kapanmıyorsa sağ köşedeki oval menüyü güncelle
            if not self.curtain.is_closing:
                selected_idx = self.menu.update(fingers, frame.shape[1], frame.shape[0], now)
                if selected_idx is not None:
                    self.switch_mode(selected_idx)

            # 4. Aktif enstrüman sahnesini güncelle ve çiz
            #    Menü açıkken veya perde kapanırken yanlışlıkla enstrüman çalınmaz
            _, active_mode = self.modes[self.current_idx]
            active_fingers = [] if (self.menu.is_open or self.curtain.is_closing) else fingers
            active_mode.update_and_draw(frame, active_fingers, cam_preview=cam_preview)

            # 5. Sade üst başlık, sağ köşedeki müzik menüsü ve (tetiklendiyse) kırmızı perdeyi çiz
            self.menu.draw(frame, self.current_idx, now, fingers=fingers)
            self.curtain.draw(frame, now)

            cv2.imshow("Air Studio  |  Temassiz Sanal Muzik Studyosu", frame)

            # 5. Klavye kısayollarını dinle (1 ms bekleme ile akıcı döngü)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):       # Q veya ESC -> güvenli çıkış
                break
            elif key == ord("1"):                     # 1 -> Piyano Modu
                self.switch_mode(0)
            elif key == ord("2"):                     # 2 -> Davul Modu
                self.switch_mode(1)
            elif key == ord("3"):                     # 3 -> Darbuka Modu
                self.switch_mode(2)
            elif key == ord("4"):                     # 4 -> Arp Modu
                self.switch_mode(3)
            elif key in (ord("m"), ord("M"), 32):     # M veya SPACE -> sıradaki moda geç
                self.switch_mode(self.current_idx + 1)
            elif key in (ord("b"), ord("B")):         # B -> Dark Studio <-> Dark Overlay AR
                self.bg_engine.toggle_mode()
            elif key in (ord("f"), ord("F")) and isinstance(active_mode, PianoMode):
                # F -> Piyanoda 4 Parmak (basarak/akor) <-> Tek Parmak (dokunmatik)
                active_mode.toggle_finger_mode()
            elif key in (ord("p"), ord("P")):
                # P -> Klavyeden kırmızı perde kapanış yedeği (sunum için)
                self.curtain.trigger(now)

        # Kamerayı ve OpenCV pencerelerini güvenli biçimde serbest bırak
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    AirStudioApp().run()
