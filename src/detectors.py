"""YOLO modellerini tek tip bir arayüzle saran sınıf."""

from typing import List

import numpy as np
from ultralytics import YOLO

from config import COCO_DEFAULT_CLASSES, OBB_DEFAULT_CLASSES, parse_model_spec, tr_label
from tracker import Detection


class Detector:
    """Normal (COCO) ya da hava görüntüsü (OBB) modelini aynı şekilde kullanmayı sağlar."""

    def __init__(self, spec: str, conf: float):
        path, self.imgsz = parse_model_spec(spec)
        self.name = path
        self.conf = conf
        self.model = YOLO(path)
        self.is_obb = self.model.task == "obb"
        self.classes = OBB_DEFAULT_CLASSES if self.is_obb else COCO_DEFAULT_CLASSES

    def __str__(self) -> str:
        kind = "hava görüntüsü / OBB" if self.is_obb else "normal"
        return f"{self.name} ({kind}, imgsz={self.imgsz})"

    def detect(self, frame: np.ndarray) -> List[Detection]:
        result = self.model.predict(
            frame, conf=self.conf, classes=self.classes, imgsz=self.imgsz, verbose=False,
        )[0]
        # OBB modelleri sonucu result.obb içinde, normal modeller result.boxes içinde verir
        boxes = result.obb if self.is_obb else result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        return [
            Detection(tr_label(result.names[cls]), conf, tuple(box), self.name)
            for box, cls, conf in zip(
                boxes.xyxy.cpu().numpy(),
                boxes.cls.int().cpu().tolist(),
                boxes.conf.cpu().tolist(),
            )
        ]
