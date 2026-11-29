import cv2
import numpy as np


class BackgroundEngine:
    """
    Air Studio için Modüler Arka Plan Motoru (Background Engine).
    Klavyeden 'B' tuşu ile iki farklı stüdyo arka plan modu arasında geçiş sağlar:
    1. 'Dark Overlay AR': Canlı kamera görüntüsü üzerine %65 koyulukta siyah yarı saydam
       maske çekerek kullanıcının kollarını ve hareketlerini estetik bir gölge olarak gösterir.
    2. 'Dark Studio': Kamera görüntüsünü gizleyerek enstrüman kaplamalarını, sanal bagetleri
       ve vuruş efektlerini tamamen siyah/karanlık bir stüdyo fonunda yüksek kontrastla sunar.
    """

    MODE_DARK_OVERLAY_AR = "Dark Overlay AR"
    MODE_DARK_STUDIO = "Dark Studio"

    def __init__(self, overlay_darkness: float = 0.65):
        # Varsayılan mod: Tamamen temiz karanlık stüdyo fonu ('B' ile AR moduna geçilebilir)
        self.modes = [self.MODE_DARK_STUDIO, self.MODE_DARK_OVERLAY_AR]
        self.current_idx = 0
        self.overlay_darkness = float(np.clip(overlay_darkness, 0.50, 0.85))
        self._studio_bg_cache = {}

    @property
    def current_mode(self) -> str:
        """Aktif arka plan modunun adını döndürür."""
        return self.modes[self.current_idx]

    def toggle_mode(self) -> str:
        """'Dark Overlay AR' ve 'Dark Studio' modları arasında geçiş yapar."""
        self.current_idx = (self.current_idx + 1) % len(self.modes)
        return self.current_mode

    def _get_dark_studio_canvas(self, w: int, h: int) -> np.ndarray:
        """Tamamen karanlık, merkezinde hafif stüdyo ambiyansı olan siyah fon üretir."""
        key = (w, h)
        if key not in self._studio_bg_cache:
            y, x = np.ogrid[:h, :w]
            cx, cy = w * 0.5, h * 0.45
            dist = np.sqrt(((x - cx) / (w * 0.6)) ** 2 + ((y - cy) / (h * 0.6)) ** 2)
            glow = np.clip(1.0 - dist, 0.0, 1.0) ** 2

            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            # Çok koyu antrasit/siyah stüdyo fonu (kenarlar tam siyah, merkez çok hafif derin lacivert)
            canvas[..., 0] = (10 + 18 * glow).astype(np.uint8)
            canvas[..., 1] = (10 + 14 * glow).astype(np.uint8)
            canvas[..., 2] = (12 + 12 * glow).astype(np.uint8)
            self._studio_bg_cache[key] = canvas

        return self._studio_bg_cache[key].copy()

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """
        Seçili arka plan modunu görüntü karesine (in-place) uygular.
        Not: MediaPipe el tespiti bu fonksiyondan ÖNCE ham kare üzerinde yapılmalıdır.
        """
        h, w, _ = frame.shape

        if self.current_mode == self.MODE_DARK_STUDIO:
            # 1. Mod: Tamamen karanlık/siyah stüdyo fonu
            frame[:] = self._get_dark_studio_canvas(w, h)
        else:
            # 2. Mod: %65 koyulukta yarı saydam siyah maske (Dark Overlay AR)
            keep_ratio = 1.0 - self.overlay_darkness  # 0.35 (%35 kamera ışığı, %65 siyah maske)
            cv2.convertScaleAbs(frame, dst=frame, alpha=keep_ratio, beta=0)

        return frame
