"""Birden fazla modelin tespitlerini birleştirme ve Kalman destekli çoklu nesne takibi.

Akış:
    Tespit karesi: modeller -> merge_detections -> KalmanTracker.update(tespitler)
    Ara kareler:   model çalışmaz -> KalmanTracker.predict_only() (kutular tahminle ilerler)
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from kalman import KalmanBoxFilter
from track_history import Track

Box = Tuple[float, float, float, float]  # x1, y1, x2, y2


@dataclass
class Detection:
    label: str
    conf: float
    box: Box
    source: str = ""  # hangi modelden geldiği


def iou(a: Box, b: Box) -> float:
    """İki kutunun kesişim / birleşim oranı (0 ile 1 arası)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def center_distance_ratio(a: Box, b: Box) -> float:
    """Merkezler arası uzaklık / a kutusunun köşegeni. 0 = aynı merkez, 1 = bir köşegen uzakta."""
    acx, acy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    diag = max(((a[2] - a[0]) ** 2 + (a[3] - a[1]) ** 2) ** 0.5, 1.0)
    return ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5 / diag


def merge_detections(dets: List[Detection], iou_threshold: float = 0.45) -> List[Detection]:
    """Modeller arası NMS: aynı nesneyi iki model de bulduysa güveni yüksek olanı tutar."""
    kept: List[Detection] = []
    for d in sorted(dets, key=lambda d: d.conf, reverse=True):
        if all(iou(d.box, k.box) < iou_threshold for k in kept):
            kept.append(d)
    return kept


@dataclass
class _TrackState:
    det: Detection
    kf: KalmanBoxFilter = field(init=False)
    hits: int = 1
    misses: int = 0     # üst üste kaç tespit karesinde bulunamadı
    track_id: int = -1  # en az min_hits tespit karesinde görülene kadar -1 (onaysız)

    def __post_init__(self) -> None:
        self.kf = KalmanBoxFilter(self.det.box)

    def as_track(self) -> Track:
        return Track(self.track_id, self.det.label, self.det.conf, self.kf.box)


class KalmanTracker:
    """Kalman filtresiyle hareket tahmini yapan çoklu nesne takipçisi.

    - Her karede her nesnenin yeni konumu Kalman ile tahmin edilir.
    - Tespit karelerinde yeni kutular, TAHMİN EDİLEN kutularla iki aşamada eşleştirilir:
        1) IoU (örtüşme) ile,
        2) kalanlar merkez uzaklığıyla (hızı henüz öğrenilmemiş hızlı nesneler için).
      Böylece hızlı giden ya da birkaç kare kaybolan nesneler numarasını korur.
    - Bir nesne `min_hits` tespit karesinde görülünce kalıcı ID alır.
    - `max_misses` tespit karesi boyunca bulunamayan nesne silinir.
    """

    def __init__(self, iou_threshold: float = 0.3, min_hits: int = 2, max_misses: int = 5,
                 distance_gate: float = 1.0):
        self.iou_threshold = iou_threshold
        self.distance_gate = distance_gate  # köşegen cinsinden en fazla merkez uzaklığı
        self.min_hits = min_hits
        self.max_misses = max_misses
        self._tracks: List[_TrackState] = []
        self._next_id = 1

    def _predict_all(self) -> None:
        for state in self._tracks:
            state.kf.predict()

    def _visible(self) -> List[Track]:
        """Son tespit karesinde görülmüş nesneler (kaybolanlar çizilmez ama hafızada tutulur)."""
        return [s.as_track() for s in self._tracks if s.misses == 0]

    def _match(self, ti: int, di: int, dets: List[Detection], used_t: set, used_d: set) -> None:
        if ti in used_t or di in used_d:
            return
        used_t.add(ti)
        used_d.add(di)
        state = self._tracks[ti]
        state.det = dets[di]
        state.kf.update(dets[di].box)
        state.hits += 1
        state.misses = 0

    def predict_only(self) -> List[Track]:
        """Modelin çalışmadığı ara karelerde çağrılır: kutular sadece tahminle ilerler."""
        self._predict_all()
        return self._visible()

    def update(self, dets: List[Detection]) -> List[Track]:
        """Tespit karelerinde çağrılır."""
        self._predict_all()

        used_t, used_d = set(), set()

        # 1. aşama: örtüşmesi en yüksek çiftler önce eşleşir
        by_iou = sorted(
            ((iou(t.kf.box, d.box), ti, di)
             for ti, t in enumerate(self._tracks)
             for di, d in enumerate(dets)),
            reverse=True,
        )
        for score, ti, di in by_iou:
            if score < self.iou_threshold:
                break
            self._match(ti, di, dets, used_t, used_d)

        # 2. aşama: eşleşmeyenler arasında merkezi en yakın olanlar
        by_distance = sorted(
            (center_distance_ratio(self._tracks[ti].kf.box, dets[di].box), ti, di)
            for ti in range(len(self._tracks)) if ti not in used_t
            for di in range(len(dets)) if di not in used_d
        )
        for dist, ti, di in by_distance:
            if dist > self.distance_gate:
                break
            self._match(ti, di, dets, used_t, used_d)

        for ti, state in enumerate(self._tracks):
            if ti not in used_t:
                state.misses += 1
        self._tracks = [t for t in self._tracks if t.misses <= self.max_misses]

        for di, d in enumerate(dets):
            if di not in used_d:
                self._tracks.append(_TrackState(det=d))

        for state in self._tracks:
            if state.track_id < 0 and state.hits >= self.min_hits:
                state.track_id = self._next_id
                self._next_id += 1
        return self._visible()

    def step(self, dets: Optional[List[Detection]]) -> List[Track]:
        """dets None ise ara kare (sadece tahmin), değilse tespit karesi."""
        return self.predict_only() if dets is None else self.update(dets)
