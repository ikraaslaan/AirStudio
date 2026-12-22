"""
curtain_exit.py - Parmak Şıklatma Algılama ve Kırmızı Kadife Perde Kapanışı
---------------------------------------------------------------------------
Hangi enstrüman modunda olunursa olunsun, normal çalışma sırasında ekranda
hiçbir görsel göstermeden arka planda parmak şıklatma hareketini takip eder:
- Aşama 1 (Hazırlık / Pinch): Başparmak ucu (#4) ile orta parmak ucu (#12)
  birbirine yaklaşıp sıkıştırılır (d(P4, P12) / avuç < 0.36).
- Aşama 2 (Şıklatma / Snap): 0.45 sn içinde iki parmak hızla ayrılır ve orta
  parmak avuca doğru fırlar → sol ve sağdan tam boy kırmızı kadife tiyatro
  perdeleri ekranı tamamen kapatıp uygulamayı güvenli şekilde sonlandırır.
"""

import math
import cv2
import numpy as np
from ui_helper import draw_rounded_panel, draw_text_tr


class CurtainExitController:
    """
    Tüm enstrüman modlarından bağımsız çalışan parmak şıklatma + tiyatro perdesi kapanışı.
    """

    # Piyano/Davul/Darbuka çalarken sahte tetiklemeyi önlemek için sıkı şıklatma eşikleri:
    PINCH_THRESHOLD = 0.25      # Başparmak (#4) ve orta parmak (#12) sıkı temas eşiği
    PINCH_MIN_FRAMES = 4        # En az 4 kare (~0.13 sn) bilinçli sıkıştırma hazırlığı
    SNAP_OPEN_THRESHOLD = 0.65  # Şıklatma anında iki parmağın keskin açılma eşiği
    SNAP_MIN_DELTA = 0.36       # Hazırlık -> şıklatma arası en az ani açılma sıçraması
    SNAP_MIN_SPEED = 2.2        # Saniyede en az 2.2 avuç-boyu ayrılma hızı (yavaş açılmayı eler)
    ARM_WINDOW_SEC = 0.30       # Sıkıştırmadan sonra şıklatma patlamasını bekleme süresi (sn)

    CLOSE_DURATION = 1.45       # İki perdenin kenarlardan merkeze tam kapanma süresi (sn)
    HOLD_DURATION = 0.75        # Tam kapandıktan sonra kapanış yazısını gösterme süresi (sn)

    def __init__(self):
        self.is_closing = False
        self._close_start_t = 0.0
        # Her el için şıklatma hazırlık durumu: {"pinch_frames", "armed_until", "min_pinch", "mid_wrist"}
        self._hand_state = {}
        self._curtain_cache = {}  # Pilili kadife perde dokusunu 1 kez üretip önbellekte saklar

    def trigger(self, now: float):
        """Kırmızı kadife tiyatro perdesi kapanış animasyonunu başlatır."""
        if not self.is_closing:
            self.is_closing = True
            self._close_start_t = now

    def update(self, fingers: list[dict], now: float) -> bool:
        """
        Her karede parmak şıklatma hareketini kontrol eder.
        Perde kapanışı ve bekleme süresi tamamlandığında True döndürür (main.py döngüden çıkar).
        """
        # Perde zaten kapanıyorsa animasyonun bitip bitmediğini kontrol et
        if self.is_closing:
            elapsed = now - self._close_start_t
            return elapsed >= (self.CLOSE_DURATION + self.HOLD_DURATION)

        seen_hands = set()
        for finger in fingers:
            hand_id = finger["hand"]
            lms = finger.get("landmarks")
            if not lms or len(lms) < 21:
                continue
            seen_hands.add(hand_id)

            # Mesafeleri kameraya uzaklıktan bağımsız kılmak için avuç boyuna (P0 -> P9) oranla
            palm_size = max(0.05, math.hypot(lms[9][0] - lms[0][0], lms[9][1] - lms[0][1]))
            pinch_ratio = math.hypot(lms[4][0] - lms[12][0], lms[4][1] - lms[12][1]) / palm_size
            mid_to_thumb_base = math.hypot(lms[12][0] - lms[2][0], lms[12][1] - lms[2][1]) / palm_size
            mid_to_palm = math.hypot(lms[12][0] - lms[9][0], lms[12][1] - lms[9][1]) / palm_size

            # El dik duruyor mu (bilek avuçtan belirgin aşağıda) ve işaret parmağı (#8) yukarı açık mı?
            # Piyano çalarken parmaklar aşağı bükülü/yatay olduğundan bu kural sahte çıkışı engeller.
            hand_upright = (lms[0][1] - lms[9][1]) > (0.45 * palm_size)
            index_up = (lms[6][1] - lms[8][1]) > (0.20 * palm_size)

            st = self._hand_state.setdefault(
                hand_id,
                {"pinch_frames": 0, "armed_until": 0.0, "armed_t": 0.0, "min_pinch": 1.0},
            )

            # Aşama 1: Dik elde işaret parmağı açıkken başparmak (#4) ve orta parmak (#12) sıkı temas
            if hand_upright and index_up and pinch_ratio < self.PINCH_THRESHOLD:
                st["pinch_frames"] += 1
                if st["pinch_frames"] >= self.PINCH_MIN_FRAMES:
                    st["armed_until"] = now + self.ARM_WINDOW_SEC
                    st["armed_t"] = now
                    st["min_pinch"] = min(st["min_pinch"], pinch_ratio)
            else:
                st["pinch_frames"] = 0
                # Aşama 2: Kısa pencerede patlayıcı ayrılma + orta parmağın avuç/başparmak köküne çarpması
                if hand_upright and now <= st["armed_until"]:
                    dt_snap = max(0.02, now - st["armed_t"])
                    delta_open = pinch_ratio - st["min_pinch"]
                    open_speed = delta_open / dt_snap
                    mid_whipped = (mid_to_thumb_base < 0.62) or (mid_to_palm < 0.55)
                    if (
                        pinch_ratio >= self.SNAP_OPEN_THRESHOLD
                        and delta_open >= self.SNAP_MIN_DELTA
                        and open_speed >= self.SNAP_MIN_SPEED
                        and mid_whipped
                    ):
                        self.trigger(now)
                        return False
                elif now > st["armed_until"]:
                    st["min_pinch"] = 1.0

        # Kameradan çıkan ellerin şıklatma durumunu temizle
        for hid in list(self._hand_state.keys()):
            if hid not in seen_hands:
                del self._hand_state[hid]

        return False

    def _get_curtain_panels(self, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Tam ekran yüksekliğinde pilili koyu kırmızı kadife sol ve sağ perde panellerini
        (iç kenarlarında zarif altın şeritle) bir kez üretip önbellekte saklar.
        """
        key = (w, h)
        if key not in self._curtain_cache:
            half_w = (w + 1) // 2
            x = np.linspace(0.0, 1.0, half_w, dtype=np.float32)[None, :]
            y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

            # 8 doğal tiyatro perdesi pilisi + üstten/alttan yumuşak kadife gölgeleme
            pleats = 0.5 + 0.5 * np.sin(x * 8.0 * 2.0 * np.pi + 0.4 * np.sin(y * 3.0))
            pleat_light = 0.38 + 0.62 * (pleats ** 1.35)
            vert_shade = 0.72 + 0.28 * np.sin(np.pi * np.clip(y * 0.92 + 0.04, 0.0, 1.0))
            shade = pleat_light * vert_shade

            # Derin kadife yakut/bordo kırmızı tonları (BGR)
            panel = np.zeros((h, half_w, 3), dtype=np.uint8)
            panel[..., 0] = np.clip(18.0 * shade + 6.0, 0, 255).astype(np.uint8)   # B
            panel[..., 1] = np.clip(20.0 * shade + 5.0, 0, 255).astype(np.uint8)   # G
            panel[..., 2] = np.clip(158.0 * shade + 24.0, 0, 255).astype(np.uint8) # R

            # Sol perdenin merkeze bakan sağ kenarına ince işlemeli altın şerit
            left_panel = panel.copy()
            left_panel[:, -10:-4] = (55, 138, 198)   # Koyu altın kenar
            left_panel[:, -7:-5] = (125, 210, 250)   # Parlak altın dikiş çizgisi
            left_panel[:, -4:] = (14, 14, 58)        # İç kenar gölgesi

            # Sağ perde: sol perdenin yatay aynası (birebir simetrik pililer ve altın şerit)
            right_panel = cv2.flip(left_panel, 1)
            self._curtain_cache[key] = (left_panel, right_panel)

        return self._curtain_cache[key]

    def draw(self, frame: np.ndarray, now: float):
        """
        Yalnızca parmak şıklatıldığında görünür; sol ve sağ kenardan tam boy pilili
        kırmızı kadife perdeleri merkeze doğru yumuşakça kapatır.
        """
        if not self.is_closing:
            return

        h, w, _ = frame.shape
        elapsed = now - self._close_start_t
        raw_p = min(1.0, max(0.0, elapsed / self.CLOSE_DURATION))
        # Ease-in-out S eğrisi: yavaş başlayıp akıcı biçimde ortada birleşir
        progress = raw_p * raw_p * (3.0 - 2.0 * raw_p)

        left_panel, right_panel = self._get_curtain_panels(w, h)
        half_w = left_panel.shape[1]
        cur_w = int(round(half_w * progress))
        if cur_w <= 0:
            return

        # Perdelerin önündeki sahneye yumuşak gölge düşür (derinlik hissi)
        shadow_w = min(28, w // 2 - cur_w)
        if shadow_w > 0:
            grad = np.linspace(0.45, 1.0, shadow_w, dtype=np.float32)[None, :, None]
            l_roi = frame[:, cur_w : cur_w + shadow_w].astype(np.float32)
            frame[:, cur_w : cur_w + shadow_w] = (l_roi * grad).astype(np.uint8)
            r_start = w - cur_w - shadow_w
            r_roi = frame[:, r_start : w - cur_w].astype(np.float32)
            frame[:, r_start : w - cur_w] = (r_roi * grad[:, ::-1, :]).astype(np.uint8)

        # Sol perde (sol kenardan sağa doğru açılır) ve sağ perde (sağ kenardan sola doğru)
        frame[:, :cur_w] = left_panel[:, half_w - cur_w :]
        frame[:, w - cur_w :] = right_panel[:, :cur_w]

        # Perdeler merkeze yaklaşıp tamamen kapandığında ortada zarif stüdyo kapanış plakası belirir
        if raw_p > 0.78:
            txt_alpha = min(1.0, (raw_p - 0.78) / 0.22)
            cx, cy = w // 2, h // 2
            draw_rounded_panel(
                frame,
                cx - 210,
                cy - 54,
                cx + 210,
                cy + 58,
                radius=18,
                fill_color=(18, 12, 22),
                alpha=0.86 * txt_alpha,
                border_color=(115, 195, 240),
                border_thickness=1,
            )
            gold_c = tuple(int(c * txt_alpha) for c in (125, 210, 250))
            white_c = tuple(int(c * txt_alpha) for c in (242, 244, 248))
            draw_text_tr(frame, "A I R   S T U D I O", cx, cy - 14, size=30, color=white_c, bold=True, align="center")
            draw_text_tr(frame, "Teşekkürler", cx, cy + 28, size=16, color=gold_c, bold=False, align="center")
