import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

# ── Config ──────────────────────────────────────────────
MODEL_PATH      = "yolov8n.pt"
PERSON_CLASS_ID = 0
BALL_CLASS_ID   = 32
OBS_DEVICE_IDX  = 0
OUTPUT_W        = 1280
OUTPUT_H        = 720
CONF_THRESHOLD  = 0.35

# Jarak maksimum (pixel) pemain ke bola biar dianggap "bawa bola"
# Kalau bola jauh dari semua pemain (misal sedang melayang), nggak ada yang dapat indikator
MAX_BALL_DISTANCE = 120
# ────────────────────────────────────────────────────────

model = YOLO(MODEL_PATH)

triangle_annotator = sv.TriangleAnnotator(
    color=sv.Color.from_hex("#FFD700"),  # kuning gold
    base=22,
    height=18,
    position=sv.Position.TOP_CENTER,
)

ellipse_annotator = sv.EllipseAnnotator(
    color=sv.Color.from_hex("#FFD700"),  # kuning gold, matching segitiga
    thickness=2,
    start_angle=-45,
    end_angle=235,
)

tracker = sv.ByteTrack()

cap = cv2.VideoCapture(OBS_DEVICE_IDX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, OUTPUT_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, OUTPUT_H)

if not cap.isOpened():
    print("❌ OBS Virtual Camera tidak ditemukan.")
    print("   Pastikan OBS sudah START Virtual Camera.")
    exit()

print("✅ Terhubung ke OBS Virtual Camera")
print("▶  Tekan 'f' untuk fullscreen, 'q' untuk keluar")

cv2.namedWindow("Football Overlay", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Football Overlay", OUTPUT_W, OUTPUT_H)


def get_center(xyxy):
    """Hitung titik tengah dari bounding box [x1, y1, x2, y2]"""
    return np.array([
        (xyxy[0] + xyxy[2]) / 2,
        (xyxy[1] + xyxy[3]) / 2,
    ])


def find_ball_carrier(persons, balls):
    """
    Cari pemain yang paling dekat dengan bola.
    Return: sv.Detections berisi 1 pemain (ball carrier), atau None kalau bola nggak ada / terlalu jauh.
    """
    if len(balls) == 0 or len(persons) == 0:
        return None

    # Ambil bola pertama (biasanya cuma 1 bola di lapangan)
    ball_center = get_center(balls.xyxy[0])

    min_dist = float("inf")
    min_idx  = -1

    for i, xyxy in enumerate(persons.xyxy):
        player_center = get_center(xyxy)
        dist = np.linalg.norm(ball_center - player_center)
        if dist < min_dist:
            min_dist = dist
            min_idx  = i

    # Cek apakah jaraknya masuk threshold
    if min_dist > MAX_BALL_DISTANCE:
        return None

    # Return hanya pemain terdekat sebagai sv.Detections
    return persons[[min_idx]]


while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️  Frame drop, skip...")
        continue

    frame = cv2.resize(frame, (OUTPUT_W, OUTPUT_H))

    # ── Deteksi ──
    results    = model(frame, verbose=False, conf=CONF_THRESHOLD)[0]
    detections = sv.Detections.from_ultralytics(results)

    persons = detections[detections.class_id == PERSON_CLASS_ID]
    balls   = detections[detections.class_id == BALL_CLASS_ID]

    # Tracking
    persons = tracker.update_with_detections(persons)

    # Cari ball carrier
    ball_carrier = find_ball_carrier(persons, balls)

    # ── Annotate ──
    annotated = frame.copy()

    # Gambar bola (selalu tampil kalau terdeteksi)
    for xyxy in balls.xyxy:
        cx = int((xyxy[0] + xyxy[2]) / 2)
        cy = int((xyxy[1] + xyxy[3]) / 2)
        cv2.circle(annotated, (cx, cy), 10, (0, 220, 255), 2)

    # Indikator hanya untuk ball carrier
    if ball_carrier is not None:
        annotated = ellipse_annotator.annotate(annotated, ball_carrier)
        annotated = triangle_annotator.annotate(annotated, ball_carrier)

    cv2.imshow("Football Overlay", annotated)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("f"):
        prop = cv2.getWindowProperty("Football Overlay", cv2.WND_PROP_FULLSCREEN)
        new  = cv2.WINDOW_NORMAL if prop == cv2.WINDOW_FULLSCREEN else cv2.WINDOW_FULLSCREEN
        cv2.setWindowProperty("Football Overlay", cv2.WND_PROP_FULLSCREEN, new)

cap.release()
cv2.destroyAllWindows()
print("✅ Selesai.")