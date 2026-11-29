import os
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Windows'un modern sistem yazı tipleri (Türkçe karakter tam destekli)
_FONT_REGULAR = r"C:\Windows\Fonts\segoeui.ttf"
_FONT_BOLD = r"C:\Windows\Fonts\segoeuib.ttf"


@lru_cache(maxsize=32)
def _get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Belirtilen boyut ve kalınlık için yazı tipini önbellekten döndürür."""
    path = _FONT_BOLD if bold else _FONT_REGULAR
    if os.path.exists(path):
        return ImageFont.truetype(path, size)
    return ImageFont.load_default()


@lru_cache(maxsize=256)
def _render_text_rgba(text: str, size: int, color_bgr: tuple[int, int, int], bold: bool) -> np.ndarray:
    """Metni yalnızca kendi kapladığı küçük alanda RGBA görüntüsü olarak önbellekli çizer."""
    font = _get_font(size, bold)
    dummy = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    bbox = ImageDraw.Draw(dummy).textbbox((0, 0), text, font=font)
    pad = 4
    w = max(1, (bbox[2] - bbox[0]) + pad * 2)
    h = max(1, (bbox[3] - bbox[1]) + pad * 2)

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    # BGR -> RGB dönüşümü
    rgb = (color_bgr[2], color_bgr[1], color_bgr[0], 255)
    draw.text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=rgb)
    return np.array(img, dtype=np.uint8)


def draw_text_tr(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    size: int = 20,
    color: tuple[int, int, int] = (245, 245, 250),
    bold: bool = False,
    align: str = "left",
):
    """
    OpenCV görüntüsü üzerine keskin, Türkçe karakter destekli (Segoe UI) modern metin çizer.
    align: 'left', 'center' veya 'right'
    """
    if not text:
        return

    rgba = _render_text_rgba(text, size, color, bold)
    th, tw, _ = rgba.shape
    fh, fw, _ = frame.shape

    if align == "center":
        x1 = x - tw // 2
    elif align == "right":
        x1 = x - tw
    else:
        x1 = x
    y1 = y - th // 2

    # Ekran sınırlarına güvenli kırpma (clipping)
    sx1, sy1 = max(0, -x1), max(0, -y1)
    dx1, dy1 = max(0, x1), max(0, y1)
    dx2, dy2 = min(fw, x1 + tw), min(fh, y1 + th)
    if dx2 <= dx1 or dy2 <= dy1:
        return

    sx2 = sx1 + (dx2 - dx1)
    sy2 = sy1 + (dy2 - dy1)

    patch = rgba[sy1:sy2, sx1:sx2]
    alpha = patch[..., 3:4].astype(np.float32) / 255.0
    # RGBA (RGB) -> BGR sırası
    patch_bgr = patch[..., [2, 1, 0]].astype(np.float32)
    roi = frame[dy1:dy2, dx1:dx2].astype(np.float32)
    frame[dy1:dy2, dx1:dx2] = (patch_bgr * alpha + roi * (1.0 - alpha)).astype(np.uint8)


def draw_rounded_panel(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    radius: int = 18,
    fill_color: tuple[int, int, int] = (22, 24, 32),
    alpha: float = 0.78,
    border_color: tuple[int, int, int] | None = (75, 85, 105),
    border_thickness: int = 1,
):
    """Yarı saydam, yuvarlatılmış köşeli modern cam (glass) panel çizer."""
    h, w, _ = frame.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    pw, ph = x2 - x1, y2 - y1
    if pw <= 4 or ph <= 4:
        return

    r = min(radius, pw // 2, ph // 2)
    mask = np.zeros((ph, pw), dtype=np.uint8)

    # Köşeleri yuvarlatılmış dolgu maskesi
    cv2.rectangle(mask, (r, 0), (pw - r, ph), 255, -1)
    cv2.rectangle(mask, (0, r), (pw, ph - r), 255, -1)
    for cx, cy in ((r, r), (pw - r, r), (r, ph - r), (pw - r, ph - r)):
        cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)

    roi = frame[y1:y2, x1:x2]
    fill_layer = np.full_like(roi, fill_color)
    blended = cv2.addWeighted(fill_layer, alpha, roi, 1.0 - alpha, 0)
    roi[mask > 0] = blended[mask > 0]

    # İnce anti-aliased dış kenarlık
    if border_color is not None and border_thickness > 0:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(roi, contours, -1, border_color, border_thickness, cv2.LINE_AA)


@lru_cache(maxsize=16)
def _circle_alpha_mask(diameter: int) -> np.ndarray:
    """Yuvarlak kamera önizlemesi için yumuşak kenarlı (anti-aliased) dairesel maske üretir."""
    r = diameter / 2.0
    y, x = np.ogrid[:diameter, :diameter]
    dist = np.sqrt((x - r + 0.5) ** 2 + (y - r + 0.5) ** 2)
    mask = np.clip((r - dist) * 1.5, 0.0, 1.0).astype(np.float32)
    return mask[..., None]


_HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


def open_camera(width: int = 1280, height: int = 720) -> cv2.VideoCapture:
    """
    Windows'un modern medya sürücüsüyle (CAP_MSMF) otomatik ışık ve netlik açık şekilde
    yüksek kaliteli HD kamera akışı başlatır.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


def draw_camera_circle(
    frame: np.ndarray,
    cam_frame: np.ndarray,
    cx: int,
    cy: int,
    radius: int = 64,
    ring_color: tuple[int, int, int] = (235, 195, 75),
    fingers: list[dict] | None = None,
):
    """
    Canlı kamera ve 21 noktalı el hareketlerini sağ üstte şık, keskin ve yuvarlak
    bir önizleme dairesine yerleştirir. El iskeleti doğrudan daire çözünürlüğünde çizilir.
    """
    diameter = radius * 2
    fh, fw, _ = frame.shape
    x1, y1 = cx - radius, cy - radius
    x2, y2 = x1 + diameter, y1 + diameter
    if x1 < 0 or y1 < 0 or x2 > fw or y2 > fh:
        return

    # Geniş açıyı (sol/sağ kenarları) fazla kaybetmeden ölçekle ve hafif kontrast/netlik uygula
    ch, cw, _ = cam_frame.shape
    scale = diameter / float(ch)
    scaled_w = int(cw * scale)
    scaled = cv2.resize(cam_frame, (scaled_w, diameter), interpolation=cv2.INTER_AREA)

    # Ortadan daire genişliği kadar kes (ancak el iskeleti kırpma ofsetine göre tam hizalanır)
    offset_x = max(0, (scaled_w - diameter) // 2)
    circle_img = scaled[:, offset_x : offset_x + diameter].copy()

    # Hafif netlik ve kontrast artışı (küçük dairede cam gibi görüntü için)
    circle_img = cv2.convertScaleAbs(circle_img, alpha=1.10, beta=6)

    # 21 eklem noktasını doğrudan dairenin kendi çözünürlüğünde Sıcak Altın tonunda keskin çiz
    if fingers:
        for f in fingers:
            lms = f.get("landmarks")
            if not lms:
                continue
            pts = [(int(nx * scaled_w) - offset_x, int(ny * diameter)) for nx, ny in lms]
            for i, j in _HAND_CONNECTIONS:
                cv2.line(circle_img, pts[i], pts[j], (95, 195, 245), 1, cv2.LINE_AA)
            for idx, (px, py) in enumerate(pts):
                c = (85, 210, 255) if idx == 8 else (210, 235, 250)
                cv2.circle(circle_img, (px, py), 3 if idx == 8 else 2, c, -1, cv2.LINE_AA)

    # Yumuşak kenarlı dairesel yerleştirme (Alpha Blending)
    mask = _circle_alpha_mask(diameter)
    roi = frame[y1:y2, x1:x2].astype(np.float32)
    frame[y1:y2, x1:x2] = (circle_img.astype(np.float32) * mask + roi * (1.0 - mask)).astype(np.uint8)

    # Dış koyu çerçeve ve ince parlayan stüdyo halkası
    cv2.circle(frame, (cx, cy), radius + 3, (12, 14, 20), 4, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), radius + 1, ring_color, 2, cv2.LINE_AA)


def draw_real_hands(frame: np.ndarray, cam_frame: np.ndarray | None, fingers: list[dict]):
    """
    Landmark-Guided Real Hand Cutout:
    MediaPipe'ın 21 eklem noktasını kullanarak ham kamera görüntüsünden YALNIZCA
    kullanıcının gerçek ellerini (arkadaki oda/duvar olmadan) yumuşak kenarlı bir
    maskeyle keser ve altına hafif 3B temas gölgesi vererek 3B enstrümanın üzerine koyar.
    """
    if cam_frame is None or not fingers:
        return

    h, w, _ = frame.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    has_any = False

    # Avuç içi poligonu (Bilek + 5 parmak kökü)
    palm_indices = [0, 1, 2, 5, 9, 13, 17]

    for finger in fingers:
        lms = finger.get("landmarks")
        if not lms:
            continue
        has_any = True
        pts = [(int(nx * w), int(ny * h)) for nx, ny in lms]

        # El büyüklüğüne orantılı kalınlık (kameraya yakın/uzak mesafeye otomatik uyum)
        palm_px = max(35.0, float(np.hypot(pts[9][0] - pts[0][0], pts[9][1] - pts[0][1])))
        finger_thick = max(14, int(palm_px * 0.24))

        # 1. Avuç içi ve bilek gövdesi dolgusu
        palm_poly = np.array([pts[i] for i in palm_indices], dtype=np.int32)
        cv2.fillConvexPoly(mask, palm_poly, 255)
        cv2.polylines(mask, [palm_poly], True, 255, max(10, int(palm_px * 0.16)), cv2.LINE_AA)

        # 2. 5 parmağın her birini anatomik kalınlıkta çiz
        for i, j in _HAND_CONNECTIONS:
            cv2.line(mask, pts[i], pts[j], 255, finger_thick, cv2.LINE_AA)
        for px, py in pts:
            cv2.circle(mask, (px, py), finger_thick // 2, 255, -1, cv2.LINE_AA)

    if not has_any:
        return

    # Yalnızca ellerin bulunduğu sınırlı dikdörtgende (ROI) çalış -> çok yüksek FPS!
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return
    pad = 24
    x1, y1 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
    x2, y2 = min(w, int(xs.max()) + pad), min(h, int(ys.max()) + pad)

    roi_mask = mask[y1:y2, x1:x2]
    # Yumuşak kenar geçişi (Feathered Alpha)
    soft_mask = cv2.GaussianBlur(roi_mask, (19, 19), 0).astype(np.float32) / 255.0

    # Hafif 3B temas gölgesi (elin enstrüman yüzeyine düşen gölgesi)
    shadow_mask = np.zeros_like(soft_mask)
    sh_y, sh_x = 8, 6
    if (y2 - y1) > sh_y and (x2 - x1) > sh_x:
        shadow_mask[sh_y:, sh_x:] = soft_mask[:-sh_y, :-sh_x] * 0.42

    dst_roi = frame[y1:y2, x1:x2].astype(np.float32)
    dst_roi *= (1.0 - shadow_mask[..., None])

    # Gerçek el görüntüsünü hafif stüdyo kontrastıyla harmanla
    cam_roi = cam_frame[y1:y2, x1:x2].astype(np.float32) * 1.05
    alpha_3c = soft_mask[..., None]
    blended = np.clip(cam_roi * alpha_3c + dst_roi * (1.0 - alpha_3c), 0, 255)
    frame[y1:y2, x1:x2] = blended.astype(np.uint8)
