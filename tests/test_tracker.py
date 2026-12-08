import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from config import parse_model_spec, tr_label
from tracker import Detection, KalmanTracker, iou, merge_detections


def det(x, y, conf=0.9, label="araba", w=50, h=30):
    return Detection(label, conf, (x, y, x + w, y + h))


def test_iou_ayni_kutu_1_ayrik_kutu_0():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_iki_modelin_ayni_nesnesi_tek_kutuya_iner():
    a = det(100, 100, conf=0.6, label="kucuk arac")
    b = det(102, 101, conf=0.8, label="araba")
    c = det(400, 400, conf=0.5, label="motosiklet")
    merged = merge_detections([a, b, c])
    assert len(merged) == 2
    assert merged[0].label == "araba"  # güveni yüksek olan kalır


def test_id_ancak_ikinci_karede_verilir_ve_korunur():
    t = KalmanTracker(min_hits=2)
    first = t.update([det(100, 100)])
    assert first[0].track_id == -1
    second = t.update([det(105, 102)])
    third = t.update([det(110, 104)])
    assert second[0].track_id == 1
    assert third[0].track_id == 1


def test_iki_nesne_farkli_id_alir():
    t = KalmanTracker(min_hits=1)
    out = t.update([det(0, 0), det(300, 300)])
    assert sorted(x.track_id for x in out) == [1, 2]


def test_kisa_sure_kaybolan_nesne_ayni_id_ile_doner():
    t = KalmanTracker(min_hits=1, max_misses=3)
    t.update([det(100, 100)])
    t.update([])
    back = t.update([det(102, 100)])
    assert back[0].track_id == 1


def test_uzun_sure_kaybolan_nesne_yeni_id_alir():
    t = KalmanTracker(min_hits=1, max_misses=1)
    t.update([det(100, 100)])
    t.update([])
    t.update([])
    back = t.update([det(100, 100)])
    assert back[0].track_id == 2


def test_model_tanimi_ayristirma():
    assert parse_model_spec("yolo11n.pt:640") == ("yolo11n.pt", 640)
    assert parse_model_spec("yolo11n-obb.pt") == ("yolo11n-obb.pt", 1280)
    assert parse_model_spec(r"C:\modeller\best.pt") == (r"C:\modeller\best.pt", 1280)
    assert parse_model_spec(r"C:\modeller\best.pt:1024") == (r"C:\modeller\best.pt", 1024)


def test_turkce_etiket():
    assert tr_label("motorcycle") == "motosiklet"
    assert tr_label("bilinmeyen") == "bilinmeyen"


def test_hareketli_nesne_ara_karelerde_tahminle_ilerler():
    t = KalmanTracker(min_hits=1)
    for x in range(0, 50, 10):  # sağa doğru kare başına 10 piksel
        t.update([det(x, 100)])
    before = t.predict_only()[0].box[0]
    after = t.predict_only()[0].box[0]
    assert after - before == pytest.approx(10, abs=2)


def test_hizli_nesne_tahmin_sayesinde_ayni_id_ile_eslesir():
    # 50 piksel genişliğinde kutu, kare başına 30 piksel gidiyor.
    # Her 3 karede bir tespit: iki tespit arası 90 piksel, düz IoU ile örtüşme sıfır olurdu.
    t = KalmanTracker(min_hits=1)
    for k in range(4):  # önce hızı öğrensin (her karede tespit)
        t.update([det(30 * k, 100)])
    x = 30 * 3
    for _ in range(4):
        t.predict_only()
        t.predict_only()
        x += 90
        out = t.update([det(x, 100)])
        assert [o.track_id for o in out] == [1]


def test_kalman_hizi_ogrenir():
    from kalman import KalmanBoxFilter
    kf = KalmanBoxFilter((0, 0, 50, 30))
    for x in range(5, 100, 5):
        kf.predict()
        kf.update((x, 0, x + 50, 30))
    vx, vy = kf.velocity
    assert vx == pytest.approx(5, abs=0.5)
    assert vy == pytest.approx(0, abs=0.5)


def test_uzaktaki_farkli_nesne_eslesmez():
    t = KalmanTracker(min_hits=1)
    t.update([det(0, 0)])
    out = t.update([det(500, 500)])
    assert [o.track_id for o in out] == [2]
