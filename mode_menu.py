"""
mode_menu.py - Sağ Köşede Kamera Dairesinin Altından Aşağı Açılan Işıklı Menü
-----------------------------------------------------------------------------
Sağ üstteki yuvarlak kamera dairesinin tam altında (x = w - 88, y = 212) yer alan
parlayan müzik dairesiyle tüm enstrümanlara sahneyi kapatmadan temassız geçiş sağlar:
- El `♫` dairesinde ~0.55 sn bekleyip halka 360° dolduğunda, sağ kenar boşluğu boyunca
  aşağı doğru hafif oval bir yay halinde parıldayan altın iplerle bağlı daireler açılır.
- Menü açıldıktan sonra el `♫` dairesinden ayrılmadan asla kendi kendine kapanmaz;
  el menü tarafında olduğu sürece kullanıcıya rahat seçim süresi tanır.
"""

import math
import cv2
import numpy as np
from ui_helper import draw_text_tr


class RadialModeMenu:
    """
    Sol üst <-> sağ üst simetrik, aşağı doğru açılan oval enstrüman seçici menüsü.
    Ayrıca ekranın üst ortasındaki ortak AIR STUDIO başlık panelini de çizer.
    """

    HUB_RIGHT_OFFSET = 88   # Sağ üst kamera dairesiyle (w - 88) birebir dikey hizada
    HUB_Y = 212             # Kamera dairesi ve 'El Algılandı' yazısının hemen altı
    HUB_RADIUS = 28         # Müzik dairesinin görsel yarıçapı (px)
    NODE_RADIUS = 34        # Açılan enstrüman dairelerinin yarıçapı (px, enstrümanlarla çakışmaz)
    OPEN_DWELL = 0.55       # Menüyü açmak/kapatmak için merkezde bekleme süresi (sn)
    SELECT_DWELL = 0.42     # Açık menüde bir enstrümanı seçmek için bekleme süresi (sn)
    ANIM_DURATION = 0.24    # Açılış/kapanış yay animasyonu süresi (sn)
    AUTO_CLOSE_SEC = 10.0   # El menü bölgesinden tamamen uzaklaştıktan sonra otomatik kapanma (sn)

    def __init__(self, labels: list[str]):
        self.labels = list(labels)
        self.is_open = False
        self.anim_progress = 0.0        # 0.0 (kapalı) -> 1.0 (tam açık)
        self._last_t = None

        # Anlık 1-2 karelik el kopmalarına dayanıklı yumuşak dolum sayaçları [0.0 - 1.0]
        self._hub_progress = 0.0
        # Menü açıldıktan sonra el daireden ayrılmadan yanlışlıkla geri kapanmasını önler
        self._must_leave_hub = False

        self._hover_idx = None
        self._node_progress = 0.0
        self._last_interact_t = 0.0

    def _get_hub_pos(self, w: int) -> tuple[int, int]:
        """Sağ üst kamera dairesinin hemen altındaki ana müzik dairesinin (hx, hy) merkezini döndürür."""
        return w - self.HUB_RIGHT_OFFSET, self.HUB_Y

    @staticmethod
    def _hand_touch_points(fingers: list[dict], w: int, h: int) -> list[tuple[int, int]]:
        """
        Sağ kenarda rahat algılama için her elin işaret ucu (#8), orta parmak ucu (#12),
        başparmak ucu (#4) ve avuç içi (#9) koordinatlarını birlikte döndürür.
        """
        pts = []
        for f in fingers:
            pts.append((f["x"], f["y"]))
            if "palm_x" in f and "palm_y" in f:
                pts.append((f["palm_x"], f["palm_y"]))
            lms = f.get("landmarks")
            if lms and len(lms) > 12:
                pts.append((int(lms[12][0] * w), int(lms[12][1] * h)))
                pts.append((int(lms[4][0] * w), int(lms[4][1] * h)))
        return pts

    def _get_node_positions(self, w: int, h: int, anim: float) -> list[tuple[int, int]]:
        """
        Enstrüman dairelerini sağ köşedeki müzik ikonunun altından aşağı doğru hafif
        oval bir yay üzerinde sıralar; hiçbir enstrümanın alanına girmez.
        """
        hx, hy = self._get_hub_pos(w)
        n = len(self.labels)
        if n == 0:
            return []

        eased = 1.0 - (1.0 - anim) ** 3
        start_y = hy + 84.0
        spacing = min(86.0, (h - start_y - 105.0) / max(1, n - 1))

        positions = []
        for idx in range(n):
            u = idx / float(max(1, n - 1)) if n > 1 else 0.5
            target_y = start_y + idx * spacing
            # Sağ şeritte zarif içe kavisli oval yay (x ≈ 1162..1188 -> enstrümanlara sıfır temas)
            arch_x = math.sin(math.pi * u) * 26.0
            target_x = hx - 4.0 - arch_x
            nx = int(hx + (target_x - hx) * eased)
            ny = int(hy + (target_y - hy) * eased)
            positions.append((nx, ny))
        return positions

    def close(self):
        """Menüyü temizce kapatır ve bekletme sayaçlarını sıfırlar."""
        self.is_open = False
        self._hover_idx = None
        self._node_progress = 0.0
        self._hub_progress = 0.0

    def update(self, fingers: list[dict], w: int, h: int, now: float) -> int | None:
        """
        Öklid mesafesi ve yumuşak zamansal bekletme (Dwell-Time) ile menüyü günceller.
        Bir enstrüman seçilirse indeksini, aksi halde None döndürür.
        """
        if self._last_t is None:
            self._last_t = now
        dt = max(1e-3, min(0.1, now - self._last_t))
        self._last_t = now

        step = dt / self.ANIM_DURATION
        if self.is_open:
            self.anim_progress = min(1.0, self.anim_progress + step)
        else:
            self.anim_progress = max(0.0, self.anim_progress - step)

        hx, hy = self._get_hub_pos(w)
        hit_hub_r = self.HUB_RADIUS + 34  # Sağ kenarda rahat yakalama için 62 px algılama alanı
        touch_pts = self._hand_touch_points(fingers, w, h)

        # 1. Sağ köşedeki müzik dairesinde bekletme kontrolü (el ayrılmadan geri kapanmaz)
        in_hub = any(math.hypot(px - hx, py - hy) <= hit_hub_r for px, py in touch_pts)
        if not in_hub:
            self._must_leave_hub = False

        if in_hub and not self._must_leave_hub:
            self._last_interact_t = now
            self._hub_progress = min(1.0, self._hub_progress + dt / self.OPEN_DWELL)
            if self._hub_progress >= 1.0:
                self.is_open = not self.is_open
                self._hub_progress = 0.0
                self._must_leave_hub = True  # El daireden çıkıp tekrar girmeden menü kapanmasın!
                self._hover_idx = None
                self._node_progress = 0.0
                self._last_interact_t = now
                return None
        else:
            self._hub_progress = max(0.0, self._hub_progress - dt * 1.6)

        # 2. Menü açıkken aşağı doğru dizili enstrüman dairelerinde bekletme kontrolü
        if not self.is_open:
            self._hover_idx = None
            self._node_progress = 0.0
            return None

        # El ekranın sağ menü tarafındayken zaman aşımını sürekli yenile (rahat seçim)
        if any(px >= w - 300 for px, _ in touch_pts):
            self._last_interact_t = now

        if self.anim_progress < 0.72:
            return None

        nodes = self._get_node_positions(w, h, self.anim_progress)
        hit_node_r = self.NODE_RADIUS + 18

        hovered = None
        for idx, (nx, ny) in enumerate(nodes):
            if any(math.hypot(px - nx, py - ny) <= hit_node_r for px, py in touch_pts):
                hovered = idx
                break

        if hovered is not None:
            self._last_interact_t = now
            if hovered != self._hover_idx:
                self._hover_idx = hovered
                self._node_progress = dt / self.SELECT_DWELL
            else:
                self._node_progress = min(1.0, self._node_progress + dt / self.SELECT_DWELL)
                if self._node_progress >= 1.0:
                    chosen = hovered
                    self.close()
                    self._must_leave_hub = True
                    return chosen
        else:
            self._node_progress = max(0.0, self._node_progress - dt * 1.8)
            if self._node_progress <= 0.01:
                self._hover_idx = None
            if (now - self._last_interact_t) > self.AUTO_CLOSE_SEC:
                self.close()

        return None

    @staticmethod
    def _draw_music_note_icon(frame: np.ndarray, cx: int, cy: int, color: tuple[int, int, int]):
        """Merkez daire içine OpenCV vektör çizimiyle keskin çift sekizlik müzik notası (♫) çizer."""
        cv2.ellipse(frame, (cx - 7, cy + 8), (6, 4), -22, 0, 360, color, -1, cv2.LINE_AA)
        cv2.ellipse(frame, (cx + 7, cy + 6), (6, 4), -22, 0, 360, color, -1, cv2.LINE_AA)
        cv2.line(frame, (cx - 2, cy + 7), (cx - 2, cy - 9), color, 2, cv2.LINE_AA)
        cv2.line(frame, (cx + 12, cy + 5), (cx + 12, cy - 11), color, 2, cv2.LINE_AA)
        cv2.line(frame, (cx - 2, cy - 9), (cx + 12, cy - 11), color, 3, cv2.LINE_AA)
        cv2.line(frame, (cx - 2, cy - 4), (cx + 12, cy - 6), color, 2, cv2.LINE_AA)

    @staticmethod
    def _bezier_curve(p0: tuple[int, int], p1: tuple[float, float], p2: tuple[int, int], steps: int = 16) -> np.ndarray:
        """İki nokta arasında hafif kavisli ikinci derece Bezier ışık ipi noktaları üretir."""
        t = np.linspace(0.0, 1.0, steps)[:, None]
        pts = ((1 - t) ** 2) * np.array(p0) + 2 * (1 - t) * t * np.array(p1) + (t ** 2) * np.array(p2)
        return pts.astype(np.int32).reshape((-1, 1, 2))

    def draw(
        self,
        frame: np.ndarray,
        active_idx: int,
        now: float,
        fingers: list[dict] | None = None,
    ):
        """
        Üst ortadaki zarif AIR STUDIO başlığını, sağ köşedeki müzik dairesini
        ve açıksa aşağı doğru parıldayan altın iplerle bağlı oval daireleri çizer.
        """
        h, w, _ = frame.shape
        hx, hy = self._get_hub_pos(w)
        pulse = 0.5 + 0.5 * math.sin(now * 2.8)

        fx_layer = np.zeros_like(frame)

        # 1. Menü açıksa veya açılıyorsa: zincirleme kavisli altın iplerle aşağı doğru oval daireleri hazırla
        nodes = []
        cur_r = self.NODE_RADIUS
        alpha_a = self.anim_progress
        if alpha_a > 0.02:
            nodes = self._get_node_positions(w, h, alpha_a)
            # Açık menünün net seçilebilmesi için tüm sahneyi dikişsiz, hafif sinematik karart
            cv2.convertScaleAbs(frame, dst=frame, alpha=1.0 - 0.24 * alpha_a, beta=0)

            cur_r = max(12, int(self.NODE_RADIUS * (0.55 + 0.45 * alpha_a)))
            chain_pts = [(hx, hy, self.HUB_RADIUS)] + [(nx, ny, cur_r) for nx, ny in nodes]

            for idx in range(len(nodes)):
                ax, ay, ar = chain_pts[idx]
                bx, by, br = chain_pts[idx + 1]
                is_hov = (idx == self._hover_idx)
                is_act = (idx == active_idx)

                dx, dy = float(bx - ax), float(by - ay)
                dist = max(1.0, math.hypot(dx, dy))
                ux, uy = dx / dist, dy / dist
                start_pt = (int(ax + ux * ar), int(ay + uy * ar))
                end_pt = (int(bx - ux * br), int(by - uy * br))

                # Sağ kenarda hafif içe (sola) kavislenen zarif ışık ipi kontrol noktası
                ctrl_x = (start_pt[0] + end_pt[0]) * 0.5 - 12.0
                ctrl_y = (start_pt[1] + end_pt[1]) * 0.5
                curve_pts = self._bezier_curve(start_pt, (ctrl_x, ctrl_y), end_pt, steps=16)

                glow_mul = 0.95 if is_hov else (0.72 if is_act else 0.50)
                glow_col = tuple(int(c * glow_mul * alpha_a) for c in (95, 195, 245))
                cv2.polylines(fx_layer, [curve_pts], False, glow_col, 6 if is_hov else 4, cv2.LINE_AA)

                core_col = (165, 232, 255) if is_hov else ((130, 210, 248) if is_act else (105, 180, 225))
                cv2.polylines(frame, [curve_pts], False, core_col, 2 if is_hov else 1, cv2.LINE_AA)
                cv2.circle(fx_layer, end_pt, 4, tuple(int(c * alpha_a) for c in (140, 225, 255)), -1, cv2.LINE_AA)

                # İp üzerinde aşağı doğru süzülen parıltı taneciği
                bead_t = (now * 0.85 + idx * 0.24) % 1.0
                b_pt = curve_pts[min(len(curve_pts) - 1, int(bead_t * len(curve_pts)))][0]
                cv2.circle(fx_layer, (int(b_pt[0]), int(b_pt[1])), 4, tuple(int(c * alpha_a) for c in (145, 228, 255)), -1, cv2.LINE_AA)

            # Daire dış haleleri ve seçme dolum parıltıları
            for idx, (nx, ny) in enumerate(nodes):
                is_act = (idx == active_idx)
                is_hov = (idx == self._hover_idx)
                halo_mul = 0.85 if is_hov else (0.58 if is_act else 0.24)
                cv2.circle(fx_layer, (nx, ny), cur_r + 6, tuple(int(c * halo_mul * alpha_a) for c in (95, 195, 245)), 3, cv2.LINE_AA)
                if is_hov and self._node_progress > 0.01:
                    end_ang = -90.0 + 360.0 * self._node_progress
                    cv2.ellipse(fx_layer, (nx, ny), (cur_r + 4, cur_r + 4), 0, -90.0, end_ang, (95, 195, 245), 7, cv2.LINE_AA)

        # 2. Sol üst müzik dairesinin nefes alan halesi ve dolum parıltısı
        hub_r = self.HUB_RADIUS
        aura_r = hub_r + int(6 + 4 * pulse)
        aura_strength = 0.78 if (self.is_open or self._hub_progress > 0.01) else (0.38 + 0.26 * pulse)
        cv2.circle(fx_layer, (hx, hy), aura_r, tuple(int(c * aura_strength) for c in (95, 195, 245)), 4, cv2.LINE_AA)
        cv2.circle(fx_layer, (hx, hy), hub_r + 2, tuple(int(c * aura_strength * 0.65) for c in (120, 210, 255)), 2, cv2.LINE_AA)
        if self._hub_progress > 0.01:
            end_ang = -90.0 + 360.0 * self._hub_progress
            cv2.ellipse(fx_layer, (hx, hy), (hub_r + 6, hub_r + 6), 0, -90.0, end_ang, (95, 195, 245), 8, cv2.LINE_AA)

        # Toplamsal ışık katmanını daire gövdelerinden ÖNCE uygula ki yazılar jilet gibi net kalsın
        cv2.add(frame, fx_layer, dst=frame)

        # 3. Açılan enstrüman dairelerinin gövdeleri, dolum halkaları ve yazıları
        if alpha_a > 0.02:
            for idx, (nx, ny) in enumerate(nodes):
                is_act = (idx == active_idx)
                is_hov = (idx == self._hover_idx)

                fill_c = (95, 195, 245) if is_act else ((34, 40, 56) if is_hov else (20, 23, 32))
                cv2.circle(frame, (nx, ny), cur_r, fill_c, -1, cv2.LINE_AA)
                rim_c = (155, 228, 255) if (is_act or is_hov) else (95, 175, 225)
                cv2.circle(frame, (nx, ny), cur_r, rim_c, 2, cv2.LINE_AA)

                if is_hov and self._node_progress > 0.01:
                    end_ang = -90.0 + 360.0 * self._node_progress
                    cv2.ellipse(frame, (nx, ny), (cur_r + 4, cur_r + 4), 0, -90.0, end_ang, (130, 225, 255), 4, cv2.LINE_AA)

                if alpha_a > 0.45:
                    txt_c = (18, 20, 28) if is_act else (240, 244, 252)
                    label = self.labels[idx]
                    fsize = 10 if len(label) >= 7 else 11
                    draw_text_tr(frame, label, nx, ny, size=fsize, color=txt_c, bold=True, align="center")

        # 4. Sol üst ana müzik dairesi (Sağ üst kamera dairesiyle simetrik)
        hub_fill = (32, 38, 52) if self.is_open else (18, 21, 30)
        cv2.circle(frame, (hx, hy), hub_r, hub_fill, -1, cv2.LINE_AA)
        cv2.circle(frame, (hx, hy), hub_r, (105, 195, 242), 2, cv2.LINE_AA)
        icon_col = (150, 230, 255) if (self.is_open or self._hub_progress > 0.01) else (105, 200, 245)
        self._draw_music_note_icon(frame, hx, hy, icon_col)

        if self._hub_progress > 0.01:
            end_ang = -90.0 + 360.0 * self._hub_progress
            cv2.ellipse(frame, (hx, hy), (hub_r + 6, hub_r + 6), 0, -90.0, end_ang, (145, 232, 255), 4, cv2.LINE_AA)

        if alpha_a < 0.15:
            draw_text_tr(frame, "MODLAR", hx, hy + hub_r + 18, size=11, color=(125, 198, 242), bold=True, align="center")

        # 5. Üst ortada kutusuz, sade ve zarif 'A I R   S T U D I O' stüdyo başlığı
        cx, ty = w // 2, 42
        # Başlığın iki yanında yumuşakça sönümlenen ince Sıcak Altın çizgiler + ufak elmas nokta
        line_start, line_len = 136, 78
        for side in (-1, 1):
            for step in range(line_len):
                fade = 1.0 - (step / float(line_len))
                col = (int(95 * fade), int(185 * fade), int(235 * fade))
                px = cx + side * (line_start + step)
                frame[ty, px] = np.clip(frame[ty, px].astype(np.int32) + np.array(col), 0, 255).astype(np.uint8)
            cv2.circle(frame, (cx + side * (line_start - 8), ty), 2, (115, 202, 245), -1, cv2.LINE_AA)

        draw_text_tr(frame, "A I R   S T U D I O", cx, ty, size=22, color=(238, 242, 248), bold=True, align="center")

        # 6. Menü açıkken kullanıcının parmak ucunu en üstte netçe göster
        if self.is_open and fingers:
            for f in fingers:
                fx, fy = f["x"], f["y"]
                cv2.circle(frame, (fx, fy), 14, (115, 212, 252), 2, cv2.LINE_AA)
                cv2.circle(frame, (fx, fy), 5, (255, 255, 255), -1, cv2.LINE_AA)
