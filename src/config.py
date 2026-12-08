"""Sınıf listeleri, Türkçe etiketler ve model tanımı ayrıştırma."""

from typing import Tuple

# Normal (COCO) modeller: 0 insan, 1 bisiklet, 2 araba, 3 motosiklet, 5 otobüs, 7 kamyon
COCO_DEFAULT_CLASSES = [0, 1, 2, 3, 5, 7]
# Hava görüntüsü (DOTA, -obb) modelleri: 9 büyük araç, 10 küçük araç
OBB_DEFAULT_CLASSES = [9, 10]

# OpenCV Türkçe karakter (ı, ş, ü) çizemediği için harfler sade yazıldı
TR_LABELS = {
    "person": "insan",
    "bicycle": "bisiklet",
    "car": "araba",
    "motorcycle": "motosiklet",
    "bus": "otobus",
    "truck": "kamyon",
    "small vehicle": "kucuk arac",
    "large vehicle": "buyuk arac",
    "plane": "ucak",
    "ship": "gemi",
    "helicopter": "helikopter",
}

DEFAULT_IMGSZ = 1280


def parse_model_spec(spec: str, default_imgsz: int = DEFAULT_IMGSZ) -> Tuple[str, int]:
    """'yolo11n.pt:1280' -> ('yolo11n.pt', 1280). Boyut yazılmazsa varsayılan kullanılır.

    Windows yollarındaki 'C:' iki noktasıyla karışmasın diye sadece sondaki sayıya bakılır.
    """
    if ":" in spec:
        path, size = spec.rsplit(":", 1)
        if size.isdigit():
            return path, int(size)
    return spec, default_imgsz


def tr_label(name: str) -> str:
    return TR_LABELS.get(name, name)
