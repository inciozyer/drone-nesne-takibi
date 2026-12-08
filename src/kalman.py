"""Sabit hız modelli Kalman filtresi (bir kutunun hareketini tahmin etmek için).

Durum vektörü: [cx, cy, w, h, vx, vy]
    cx, cy : kutu merkezi (piksel)
    w, h   : kutu genişliği ve yüksekliği (piksel)
    vx, vy : merkezin hızı (piksel / kare)

Her karede iki adım vardır:
    predict(): "Nesne aynı hızla gitmeye devam ederse şimdi nerede olur?"
    update():  Model yeni bir kutu bulduysa, tahmini bu ölçümle düzelt.

Gürültü değerleri kutu boyutuyla ölçeklenir (DeepSORT yaklaşımı); böylece
hem kameraya yakın büyük araçlarda hem uzaktaki küçük araçlarda dengeli çalışır.
"""

from typing import Tuple

import numpy as np

Box = Tuple[float, float, float, float]  # x1, y1, x2, y2

# Konum ve hız belirsizliğinin kutu boyutuna oranı
STD_POSITION = 1 / 20
STD_VELOCITY = 1 / 160
INITIAL_VELOCITY_STD = 0.5


def box_to_z(box: Box) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=float)


def z_to_box(z: np.ndarray) -> Box:
    cx, cy, w, h = z[:4]
    return float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2)


class KalmanBoxFilter:
    _F = np.eye(6)
    _F[0, 4] = 1.0  # cx += vx
    _F[1, 5] = 1.0  # cy += vy
    _H = np.hstack([np.eye(4), np.zeros((4, 2))])  # sadece cx, cy, w, h ölçülür

    def __init__(self, box: Box):
        z = box_to_z(box)
        self.x = np.concatenate([z, [0.0, 0.0]])
        size = max(z[2], z[3], 1.0)
        # Başta hız bilinmiyor: belirsizliği büyük tutarak ilk birkaç ölçümden hızla öğrenmesini sağla
        std = [2 * STD_POSITION * size] * 4 + [INITIAL_VELOCITY_STD * size] * 2
        self.P = np.diag(np.square(std))

    @property
    def _size(self) -> float:
        return max(self.x[2], self.x[3], 1.0)

    def predict(self) -> Box:
        size = self._size
        std = [STD_POSITION * size] * 4 + [STD_VELOCITY * size] * 2
        Q = np.diag(np.square(std))
        self.x = self._F @ self.x
        self.P = self._F @ self.P @ self._F.T + Q
        self.x[2] = max(self.x[2], 1.0)  # genişlik/yükseklik negatife düşmesin
        self.x[3] = max(self.x[3], 1.0)
        return self.box

    def update(self, box: Box) -> Box:
        z = box_to_z(box)
        R = np.diag(np.square([STD_POSITION * self._size] * 4))
        y = z - self._H @ self.x                    # ölçüm ile tahmin arasındaki fark
        S = self._H @ self.P @ self._H.T + R
        K = self.P @ self._H.T @ np.linalg.inv(S)   # Kalman kazancı
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self._H) @ self.P
        return self.box

    @property
    def box(self) -> Box:
        return z_to_box(self.x)

    @property
    def velocity(self) -> Tuple[float, float]:
        """Piksel / kare cinsinden hız (ileride km/s tahmini için)."""
        return float(self.x[4]), float(self.x[5])
