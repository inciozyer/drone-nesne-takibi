import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from fps_counter import FPSCounter
from track_history import Track, TrackHistory


class FakeClock:
    def __init__(self, step: float):
        self.t = 0.0
        self.step = step

    def __call__(self) -> float:
        self.t += self.step
        return self.t


def test_fps_sabit_hizda_dogru_hesaplanir():
    counter = FPSCounter(window=10, clock=FakeClock(step=0.04))  # 25 FPS
    for _ in range(20):
        counter.tick()
    assert counter.fps == pytest.approx(25.0)
    assert counter.average_fps == pytest.approx(25.0)
    assert counter.total_frames == 20


def test_fps_tek_karede_sifir():
    counter = FPSCounter(clock=FakeClock(step=0.1))
    counter.tick()
    assert counter.fps == 0.0


def test_track_merkezi():
    assert Track(1, "car", 0.9, (0, 0, 100, 50)).center == (50, 25)


def test_iz_uzunlugu_sinirlanir():
    h = TrackHistory(max_len=3)
    for x in range(5):
        h.update([Track(7, "car", 0.9, (x, 0, x, 0))])
    assert h.trail(7) == [(2, 0), (3, 0), (4, 0)]


def test_kaybolan_id_silinir_ama_sayilir():
    h = TrackHistory(max_missing=2)
    h.update([Track(1, "person", 0.8, (0, 0, 10, 10))])
    for _ in range(3):
        h.update([])
    assert 1 not in h.active_ids
    assert h.seen_ids == {1}
