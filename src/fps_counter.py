"""Kayan pencere ile anlık FPS (saniyedeki kare sayısı) ölçümü."""

import time
from collections import deque
from typing import Callable, Deque


class FPSCounter:
    """Son `window` karenin zaman damgalarından FPS hesaplar.

    `clock` parametresi testlerde sahte saat verebilmek için vardır.
    """

    def __init__(self, window: int = 30, clock: Callable[[], float] = time.perf_counter):
        if window < 2:
            raise ValueError("window en az 2 olmalı")
        self._stamps: Deque[float] = deque(maxlen=window)
        self._clock = clock
        self.total_frames = 0
        self._start: float | None = None

    def tick(self) -> None:
        """Her işlenen karede bir kez çağır."""
        now = self._clock()
        if self._start is None:
            self._start = now
        self._stamps.append(now)
        self.total_frames += 1

    @property
    def fps(self) -> float:
        """Son pencere boyunca ortalama FPS."""
        if len(self._stamps) < 2:
            return 0.0
        elapsed = self._stamps[-1] - self._stamps[0]
        return (len(self._stamps) - 1) / elapsed if elapsed > 0 else 0.0

    @property
    def average_fps(self) -> float:
        """Başlangıçtan bu yana genel ortalama FPS."""
        if self._start is None or self.total_frames < 2:
            return 0.0
        elapsed = self._stamps[-1] - self._start
        return (self.total_frames - 1) / elapsed if elapsed > 0 else 0.0
