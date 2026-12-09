"""Panel köprüsü testleri. Panelin istemci paketi kurulu değilse atlanır."""

import sys
from argparse import ArgumentParser
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

pytest.importorskip("c2_client")

from c2_bridge import C2Bridge, add_arguments  # noqa: E402
from track_history import Track  # noqa: E402


def make_args(*extra: str):
    parser = ArgumentParser()
    add_arguments(parser)
    # Ulaşılamayan bir adres: istemci arka planda tekrar dener, test beklemez.
    return parser.parse_args(["--c2", "--c2-url", "ws://127.0.0.1:9", *extra])


def test_confirmed_tracks_become_map_tracks_with_english_callsigns() -> None:
    bridge = C2Bridge(make_args(), width=1280, height=720)
    try:
        tracks = [
            Track(5, "araba", 0.9, (600.0, 300.0, 680.0, 360.0)),
            Track(-1, "insan", 0.4, (10.0, 10.0, 20.0, 40.0)),  # henüz onaysız: gönderilmez
        ]
        mapped = bridge.mapper.to_tracks(bridge.detections(tracks))

        assert [t["callsign"] for t in mapped] == ["CAR-5"]
        # Tam aşağı bakan kamera: görüntü ortasına yakın nesne kameranın hemen altındadır.
        assert mapped[0]["lat"] == pytest.approx(39.9208, abs=0.001)
        assert mapped[0]["lon"] == pytest.approx(32.8541, abs=0.001)
        assert bridge.sensor["footprint"] is not None
    finally:
        bridge.close()


def test_sending_is_throttled() -> None:
    bridge = C2Bridge(make_args(), width=1280, height=720, send_hz=1)
    try:
        track = Track(1, "kamyon", 0.8, (600.0, 300.0, 680.0, 360.0))
        for _ in range(10):
            bridge.send([track])
        assert bridge.client._queue.qsize() == 1
    finally:
        bridge.close()
