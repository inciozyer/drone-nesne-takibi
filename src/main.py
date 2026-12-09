"""Drone görüntülerinde nesne tespiti ve takibi (bir ya da birden fazla YOLO modeli).

Örnekler:
    # Tek model (tepeden çekim için)
    python src/main.py --source videos/ornek.mp4 --save

    # İki model birlikte: arabalar için hava modeli, motor/insan için normal model
    python src/main.py --source videos/ornek.mp4 --save --models yolo11n-obb.pt:1024 yolo11n.pt:1280

    # Modelleri her karede çalıştır (en yavaş, en doğru)
    python src/main.py --source videos/ornek.mp4 --detect-every 1

    # İzleri Görev Kontrol Paneli'nde haritada göster (panel açık olmalı)
    python src/main.py --source videos/ornek.mp4 --c2 --cam-lat 39.9208 --cam-lon 32.8541 --cam-alt 120
"""

import argparse
import time
from collections import defaultdict
from pathlib import Path

import cv2

from c2_bridge import C2Bridge, add_arguments as add_c2_arguments
from detectors import Detector
from draw import draw_hud, draw_tracks
from fps_counter import FPSCounter
from track_history import TrackHistory
from tracker import KalmanTracker, merge_detections


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Drone görüntülerinde nesne tespiti ve takibi")
    p.add_argument("--source", required=True, help="Video dosyası yolu ya da webcam için 0")
    p.add_argument(
        "--models", nargs="+", default=["yolo11n-obb.pt"],
        help="Bir ya da daha fazla model. Her birine ':boyut' eklenebilir, ör. yolo11n.pt:1280",
    )
    p.add_argument("--conf", type=float, default=0.2, help="Minimum güven skoru")
    p.add_argument("--merge-iou", type=float, default=0.45,
                   help="İki modelin kutusu bu orandan fazla örtüşürse aynı nesne sayılır")
    p.add_argument("--detect-every", type=int, default=3,
                   help="Modelleri kaç karede bir çalıştır; aradaki kareler Kalman tahminiyle doldurulur")
    p.add_argument("--save", action="store_true", help="Sonucu outputs/ klasörüne kaydet")
    p.add_argument("--snapshots", type=int, default=0,
                   help="Videodan eşit aralıklarla bu kadar ekran görüntüsünü docs/ klasörüne kaydet (README için)")
    p.add_argument("--no-show", action="store_true", help="Pencere açma (sadece kaydet)")
    add_c2_arguments(p)
    return p.parse_args()


def open_writer(cap: cv2.VideoCapture, source: str) -> tuple[cv2.VideoWriter, Path]:
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    name = "webcam" if source.isdigit() else Path(source).stem
    out_path = out_dir / f"{name}_takip.mp4"
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    return writer, out_path


def plan_snapshots(total_frames: int, count: int) -> list[int]:
    """Videoyu count+1 eşit parçaya bölüp ara noktaların kare numaralarını döndürür.

    Video kare sayısını bildirmiyorsa (bazı mp4'ler ve webcam) her 60 karede bir alınır.
    """
    if count <= 0:
        return []
    if total_frames <= 0:
        return [60 * (i + 1) for i in range(count)]
    return [total_frames * (i + 1) // (count + 1) for i in range(count)]


def save_snapshot(frame, number: int) -> Path:
    out_dir = Path("docs")
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"ekran_{number}.png"
    if not cv2.imwrite(str(path), frame):
        print(f"UYARI: {path} yazılamadı")
    return path


def main() -> None:
    args = parse_args()
    if args.detect_every < 1:
        raise SystemExit("--detect-every en az 1 olmalı")
    detectors = [Detector(spec, args.conf) for spec in args.models]
    for d in detectors:
        print(f"Model: {d}")

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Kaynak açılamadı: {args.source}")

    writer, out_path = open_writer(cap, args.source) if args.save else (None, None)
    bridge = None
    if args.c2:
        bridge = C2Bridge(args, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                          int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        print(f"Panele gönderiliyor: {args.c2_url} (kaynak: {args.c2_source})")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    snapshot_frames = plan_snapshots(total_frames, args.snapshots)
    saved_snapshots: list[Path] = []
    best_frame, best_count = None, 0  # en çok nesnenin göründüğü kare (yedek ekran görüntüsü)
    if args.snapshots:
        print(f"Videodaki kare sayısı: {total_frames if total_frames > 0 else 'bilinmiyor'}")
    fps = FPSCounter()
    tracker = KalmanTracker()
    history = TrackHistory()
    frames_with_detection = 0
    model_time = defaultdict(float)  # model başına toplam süre (sn)
    model_hits = defaultdict(int)    # model başına toplam tespit sayısı
    detection_frames = 0             # modellerin çalıştığı kare sayısı
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            is_detection_frame = frame_idx % args.detect_every == 0
            frame_idx += 1

            if is_detection_frame:
                detection_frames += 1
                detections = []
                for det in detectors:
                    t0 = time.perf_counter()
                    found = det.detect(frame)
                    model_time[det.name] += time.perf_counter() - t0
                    model_hits[det.name] += len(found)
                    detections.extend(found)
                merged = merge_detections(detections, args.merge_iou) if len(detectors) > 1 else detections
                tracks = tracker.step(merged)
            else:
                tracks = tracker.step(None)  # model yok, sadece Kalman tahmini
            if tracks:
                frames_with_detection += 1

            history.update([t for t in tracks if t.track_id >= 0])
            if bridge is not None:
                bridge.send(tracks)
            fps.tick()
            draw_tracks(frame, tracks, history)
            draw_hud(frame, fps.fps, len(tracks), len(history.seen_ids),
                     mode="TESPIT" if is_detection_frame else "TAHMIN")

            # Hedef kareye gelindiyse ve ekranda en az bir nesne varsa görüntüyü kaydet
            if snapshot_frames and frame_idx - 1 >= snapshot_frames[0] and tracks:
                snapshot_frames.pop(0)
                saved_snapshots.append(save_snapshot(frame, len(saved_snapshots) + 1))
            if args.snapshots and len(tracks) > best_count:
                best_frame, best_count = frame.copy(), len(tracks)

            if writer is not None:
                writer.write(frame)
            if not args.no_show:
                cv2.imshow("Drone Nesne Takibi (cikis: q, ekran goruntusu: s)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):  # elle ekran görüntüsü
                    path = save_snapshot(frame, len(saved_snapshots) + 1)
                    saved_snapshots.append(path)
                    print(f"Ekran görüntüsü kaydedildi: {path}")
    finally:
        cap.release()
        if bridge is not None:
            bridge.close()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    # Video bitti ya da erken kapatıldı ama istenen sayıda görüntü yoksa en kalabalık kareyi kaydet
    if len(saved_snapshots) < args.snapshots:
        if best_frame is not None:
            saved_snapshots.append(save_snapshot(best_frame, len(saved_snapshots) + 1))
        if len(saved_snapshots) < args.snapshots:
            print(f"UYARI: {args.snapshots} ekran görüntüsü istendi, {len(saved_snapshots)} kaydedilebildi. "
                  + ("Videoda hiç nesne görülmedi." if best_frame is None else
                     "Video erken kapatıldı ya da videonun çoğunda nesne yok. "
                     "Pencerede 's' tuşuyla elle de kaydedebilirsin."))

    n = max(detection_frames, 1)
    print(f"\nİşlenen kare: {fps.total_frames}")
    print(f"Modellerin çalıştığı kare: {detection_frames} (her {args.detect_every} karede bir)")
    print(f"Nesne görülen kare: {frames_with_detection}")
    print(f"Ortalama FPS: {fps.average_fps:.1f}")
    print(f"Takip edilen farklı nesne: {len(history.seen_ids)}")
    for d in detectors:
        print(f"  {d.name}: çalıştığı kare başına {1000 * model_time[d.name] / n:.0f} ms, "
              f"toplam {model_hits[d.name]} tespit")
    if out_path:
        print(f"Çıktı: {out_path}")
    for path in saved_snapshots:
        print(f"Ekran görüntüsü: {path.resolve()}")


if __name__ == "__main__":
    main()