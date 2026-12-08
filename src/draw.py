"""Kutuları, etiketleri, izleri ve bilgi panelini kareye çizer."""

from typing import List, Tuple

import cv2
import numpy as np

from track_history import Track, TrackHistory


def color_for_id(track_id: int) -> Tuple[int, int, int]:
    """Her ID için sabit, ayırt edilebilir bir renk (BGR)."""
    rng = np.random.default_rng(track_id * 9973)
    b, g, r = rng.integers(60, 255, size=3)
    return int(b), int(g), int(r)


def draw_tracks(frame: np.ndarray, tracks: List[Track], history: TrackHistory) -> None:
    for t in tracks:
        color = color_for_id(t.track_id) if t.track_id >= 0 else (180, 180, 180)
        x1, y1, x2, y2 = map(int, t.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        prefix = f"#{t.track_id} " if t.track_id >= 0 else ""
        text = f"{prefix}{t.label} {t.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, text, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        trail = history.trail(t.track_id)
        if len(trail) > 1:
            pts = np.array(trail, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2)


def draw_hud(frame: np.ndarray, fps: float, active: int, total: int, mode: str = "") -> None:
    """Sol üstte FPS, nesne sayısı ve kare türü (TESPIT / TAHMIN) paneli."""
    lines = [f"FPS: {fps:5.1f}", f"Aktif nesne: {active}", f"Toplam ID: {total}"]
    if mode:
        lines.append(f"Kare: {mode}")
    cv2.rectangle(frame, (8, 8), (210, 18 + 22 * len(lines)), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (16, 30 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
