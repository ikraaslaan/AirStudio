"""
background_engine.py - Modüler Stüdyo Arka Plan Yöneticisi
----------------------------------------------------------
Klavyeden 'B' tuşu ile iki farklı arka plan modu arasında geçiş yapılmasını sağlar:
1. 'Dark Studio'     : Sade koyu stüdyo fonu (oda gürültüsü olmadan yüksek kontrast).
2. 'Dark Overlay AR' : Canlı kamera görüntüsü üzerine %65 koyulukta yarı saydam
                       siyah maske uygular (kullanıcı kollarını gölge olarak görür).
"""

import cv2
import numpy as np


class BackgroundEngine:
    """
    Air Studio için ortak arka plan katmanı.
    main.py içinde tek bir örnek oluşturulup tüm enstrüman modüllerine aktarılır;
    böylece 'B' tuşuyla yapılan seçim mod değiştiğinde de korunur.
    """

    MODE_DARK_OVERLAY_AR = "Dark Overlay AR"
    MODE_DARK_STUDIO = "Dark Studio"

    def __init__(self, overlay_darkness: float = 0.65):
        # Varsayılan açılış modu: Dark Studio (index 0)
        self.modes = [self.MODE_DARK_STUDIO, self.MODE_DARK_OVERLAY_AR]
        self.current_idx = 0
        # Karartma oranını [0.50, 0.85] güvenli aralığında tut (%65 karartma = %35 kamera ışığı)
        self.overlay_darkness = float(np.clip(overlay_darkness, 0.50, 0.85))
        # Dark Studio fonunu her karede yeniden hesaplamamak için boyut bazlı önbellek
        self._studio_bg_cache = {}

    @property
    def current_mode(self) -> str:
        """Aktif arka plan modunun adını döndürür."""
        return self.modes[self.current_idx]

    def toggle_mode(self) -> str:
        """'Dark Studio' ile 'Dark Overlay AR' modları arasında sırayla geçiş yapar."""
        self.current_idx = (self.current_idx + 1) % len(self.modes)
        return self.current_mode

    def _get_dark_studio_canvas(self, w: int, h: int) -> np.ndarray:
        """
        Kenarları tam siyah, merkezi çok hafif derin antrasit ışıklı stüdyo fonu üretir.
        İlk çağrıda hesaplanıp _studio_bg_cache sözlüğünde saklanır.
        """
        key = (w, h)
        if key not in self._studio_bg_cache:
            y, x = np.ogrid[:h, :w]
            cx, cy = w * 0.5, h * 0.45
            dist = np.sqrt(((x - cx) / (w * 0.6)) ** 2 + ((y - cy) / (h * 0.6)) ** 2)
            glow = np.clip(1.0 - dist, 0.0, 1.0) ** 2  # Merkezden kenarlara yumuşak ışık sönümü

            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            canvas[..., 0] = (10 + 18 * glow).astype(np.uint8)  # B kanalı
            canvas[..., 1] = (10 + 14 * glow).astype(np.uint8)  # G kanalı
            canvas[..., 2] = (12 + 12 * glow).astype(np.uint8)  # R kanalı
            self._studio_bg_cache[key] = canvas

        return self._studio_bg_cache[key].copy()

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """
        Seçili arka plan modunu görüntü karesine doğrudan (in-place) uygular.
        Önemli: MediaPipe el tespiti bu metottan ÖNCE ham aydınlık kare üzerinde yapılmalıdır.
        """
        h, w, _ = frame.shape

        if self.current_mode == self.MODE_DARK_STUDIO:
            # 1. Mod: Kamera görüntüsünü gizleyip sade koyu stüdyo fonunu yerleştir
            frame[:] = self._get_dark_studio_canvas(w, h)
        else:
            # 2. Mod: Kamera parlaklığını (1 - overlay_darkness) ile çarparak %65 koyulaştır
            keep_ratio = 1.0 - self.overlay_darkness
            cv2.convertScaleAbs(frame, dst=frame, alpha=keep_ratio, beta=0)

        return frame
