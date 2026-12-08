"""Takip edilen her nesnenin geçmiş konumlarını (iz) tutar."""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Tuple

Point = Tuple[int, int]


@dataclass
class Track:
    """Tek bir karede tek bir nesnenin takip sonucu."""

    track_id: int
    label: str
    conf: float
    box: Tuple[float, float, float, float]  # x1, y1, x2, y2 (piksel)

    @property
    def center(self) -> Point:
        x1, y1, x2, y2 = self.box
        return int((x1 + x2) / 2), int((y1 + y2) / 2)


class TrackHistory:
    """ID başına son `max_len` merkez noktasını saklar.

    `max_missing` kare boyunca görünmeyen ID'ler silinir; böylece bellek şişmez.
    """

    def __init__(self, max_len: int = 30, max_missing: int = 30):
        self.max_len = max_len
        self.max_missing = max_missing
        self._points: Dict[int, Deque[Point]] = {}
        self._missing: Dict[int, int] = {}
        self.seen_ids: set[int] = set()

    def update(self, tracks: List[Track]) -> None:
        current = set()
        for t in tracks:
            current.add(t.track_id)
            self.seen_ids.add(t.track_id)
            self._points.setdefault(t.track_id, deque(maxlen=self.max_len)).append(t.center)
            self._missing[t.track_id] = 0

        for tid in list(self._points):
            if tid in current:
                continue
            self._missing[tid] += 1
            if self._missing[tid] > self.max_missing:
                del self._points[tid]
                del self._missing[tid]

    def trail(self, track_id: int) -> List[Point]:
        return list(self._points.get(track_id, []))

    @property
    def active_ids(self) -> List[int]:
        return list(self._points)
