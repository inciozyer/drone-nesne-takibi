"""İsteğe bağlı: takip sonuçlarını Görev Kontrol Paneli'ne (Mission Control Panel) gönderir.

Sadece `--c2` verilince kullanılır; bu proje panel olmadan da eskisi gibi çalışır.
Gereken paket panel deposundaki istemci SDK'sıdır:
    pip install -e C:\\projeler\\web-kontrol-paneli\\sdk\\python

Kamera konumu (enlem, boylam, yükseklik, yön, eğim, görüş açısı) ile her kutunun alt orta
noktası haritadaki bir koordinata çevrilir (düz zemin varsayımı).
"""

import time

# Türkçe etiketleri paneldeki çağrı adları için kısa İngilizce adlara çevirir (ör. CAR-5).
LABELS = {
    "araba": "car",
    "kucuk arac": "car",
    "buyuk arac": "truck",
    "kamyon": "truck",
    "otobus": "bus",
    "insan": "person",
    "motosiklet": "motorbike",
    "bisiklet": "bicycle",
    "ucak": "plane",
    "helikopter": "helicopter",
    "gemi": "ship",
}


class C2Bridge:
    def __init__(self, args, width: int, height: int, send_hz: float = 5.0):
        try:
            from c2_client import C2Client, CameraPose, GeoProjector, TrackMapper
        except ImportError as exc:  # paket kurulu değilse ne yapılacağını söyle
            raise SystemExit(
                "--c2 için panelin istemci paketi gerekli:\n"
                "  pip install -e C:\\projeler\\web-kontrol-paneli\\sdk\\python"
            ) from exc

        pose = CameraPose(
            lat=args.cam_lat,
            lon=args.cam_lon,
            height_m=args.cam_alt,
            heading_deg=args.cam_heading,
            pitch_deg=args.cam_pitch,
            hfov_deg=args.cam_hfov,
            width_px=width,
            height_px=height,
        )
        projector = GeoProjector(pose)
        self.mapper = TrackMapper(projector)
        self.sensor = {
            "id": args.c2_source,
            "name": "Drone kamerasi",
            "lat": pose.lat,
            "lon": pose.lon,
            "alt_m": pose.height_m,
            "heading_deg": pose.heading_deg % 360,
            "footprint": projector.footprint(),
        }
        self.client = C2Client(args.c2_source, url=args.c2_url, api_key=args.c2_key).start()
        self.min_interval = 1.0 / send_hz
        self._last_sent = 0.0

    def detections(self, tracks):
        """Onaylı izleri (track_id >= 0) SDK'nın Detection nesnelerine çevirir."""
        from c2_client import Detection

        return [
            Detection(t.track_id, tuple(t.box), LABELS.get(t.label, t.label), t.conf)
            for t in tracks
            if t.track_id >= 0
        ]

    def send(self, tracks) -> None:
        """Her karede çağrılabilir; panele saniyede en fazla `send_hz` kez gönderir."""
        now = time.monotonic()
        if now - self._last_sent < self.min_interval:
            return
        self._last_sent = now
        self.client.send_tracks(self.mapper.to_tracks(self.detections(tracks)), sensor=self.sensor)

    def close(self) -> None:
        self.client.close()
        print(f"Panele gönderilen paket: {self.client.sent} (düşen: {self.client.dropped})")


def add_arguments(p) -> None:
    g = p.add_argument_group("Görev Kontrol Paneli bağlantısı (isteğe bağlı)")
    g.add_argument("--c2", action="store_true", help="İzleri panele gönder")
    g.add_argument("--c2-url", default="ws://localhost:8000/ws/ingest")
    g.add_argument("--c2-key", default="dev-ingest-key", help="Panelin INGEST_API_KEYS anahtarı")
    g.add_argument("--c2-source", default="drone-cam", help="Panelde görünecek kaynak adı")
    # Varsayılan: Ankara Kızılay üzerinde 120 m'de, tam aşağı bakan kamera
    g.add_argument("--cam-lat", type=float, default=39.9208)
    g.add_argument("--cam-lon", type=float, default=32.8541)
    g.add_argument("--cam-alt", type=float, default=120.0, help="Yerden yükseklik (m)")
    g.add_argument("--cam-heading", type=float, default=0.0, help="Bakış yönü (derece, kuzey=0)")
    g.add_argument("--cam-pitch", type=float, default=90.0, help="Ufkun altındaki açı (90 = tam aşağı)")
    g.add_argument("--cam-hfov", type=float, default=70.0, help="Yatay görüş açısı (derece)")
