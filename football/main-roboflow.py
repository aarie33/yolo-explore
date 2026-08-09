import cv2
import numpy as np
import supervision as sv
import threading
import queue
from inference_sdk import InferenceHTTPClient

# ── Config ──────────────────────────────────────────────
ROBOFLOW_API_KEY  = "xxx"
ROBOFLOW_MODEL_ID = "football-players-detection-3zvbc/20"
ROBOFLOW_API_URL  = "https://serverless.roboflow.com"

OBS_DEVICE_IDX    = 0
OUTPUT_W          = 1280
OUTPUT_H          = 720
 
# Class mapping dari Roboflow model
# 0 = ball, 1 = player/goalkeeper, 2 = referee (diabaikan)
CLASS_MAP = {
    "ball":       0,
    "player":     1,
    "goalkeeper": 1,
    "referee":    2,
}
 
MAX_BALL_DISTANCE = 150  # pixel — naikkan kalau indikator sering hilang
QUEUE_SIZE        = 2
# ────────────────────────────────────────────────────────
 
CLIENT = InferenceHTTPClient(
    api_url=ROBOFLOW_API_URL,
    api_key=ROBOFLOW_API_KEY,
)
 
triangle_annotator = sv.TriangleAnnotator(
    color=sv.Color.from_hex("#00FF00"),
    base=24,
    height=20,
    position=sv.Position.TOP_CENTER,
)
 
ellipse_annotator = sv.EllipseAnnotator(
    color=sv.Color.from_hex("#00FF00"),
    thickness=2,
    start_angle=-45,
    end_angle=235,
)
 
tracker    = sv.ByteTrack()
frame_queue  = queue.Queue(maxsize=QUEUE_SIZE)
result_queue = queue.Queue(maxsize=QUEUE_SIZE)
stop_event   = threading.Event()
 
 
def get_center(xyxy):
    return np.array([
        (xyxy[0] + xyxy[2]) / 2,
        (xyxy[1] + xyxy[3]) / 2,
    ])
 
 
def find_ball_carrier(persons, balls):
    if len(balls) == 0 or len(persons) == 0:
        return None
 
    ball_center = get_center(balls.xyxy[0])
    min_dist, min_idx = float("inf"), -1
 
    for i, xyxy in enumerate(persons.xyxy):
        dist = np.linalg.norm(ball_center - get_center(xyxy))
        if dist < min_dist:
            min_dist, min_idx = dist, i
 
    return persons[[min_idx]] if min_dist <= MAX_BALL_DISTANCE else None
 
 
def roboflow_to_detections(result):
    predictions = result.get("predictions", [])
    if not predictions:
        return sv.Detections.empty()
 
    xyxy_list, conf_list, class_id_list = [], [], []
 
    for pred in predictions:
        x_center = pred["x"]
        y_center = pred["y"]
        w        = pred["width"]
        h        = pred["height"]
 
        x1 = x_center - w / 2
        y1 = y_center - h / 2
        x2 = x_center + w / 2
        y2 = y_center + h / 2
 
        xyxy_list.append([x1, y1, x2, y2])
        conf_list.append(pred["confidence"])
        class_id_list.append(CLASS_MAP.get(pred["class"], 2))
 
    return sv.Detections(
        xyxy=np.array(xyxy_list, dtype=float),
        confidence=np.array(conf_list, dtype=float),
        class_id=np.array(class_id_list, dtype=int),
    )
 
 
def inference_worker():
    while not stop_event.is_set():
        try:
            frame = frame_queue.get(timeout=1)
        except queue.Empty:
            continue
 
        try:
            tmp_path = "/tmp/rf_frame.jpg"
            cv2.imwrite(tmp_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            result = CLIENT.infer(tmp_path, model_id=ROBOFLOW_MODEL_ID)
 
            if result_queue.full():
                try:
                    result_queue.get_nowait()
                except queue.Empty:
                    pass
 
            result_queue.put((frame, result))
        except Exception as e:
            print(f"⚠️  Inference error: {e}")
 
 
# ── Setup capture ──
cap = cv2.VideoCapture(OBS_DEVICE_IDX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, OUTPUT_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, OUTPUT_H)
 
if not cap.isOpened():
    print("❌ OBS Virtual Camera tidak ditemukan.")
    print("   Pastikan OBS sudah START Virtual Camera.")
    exit()
 
print("✅ Terhubung ke OBS Virtual Camera")
print("✅ Mengirim frame ke Roboflow API...")
print("▶  Tekan 'f' untuk fullscreen, 'q' untuk keluar")
 
cv2.namedWindow("Football Overlay", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Football Overlay", OUTPUT_W, OUTPUT_H)
 
worker = threading.Thread(target=inference_worker, daemon=True)
worker.start()
 
last_annotated = None
 
while True:
    ret, frame = cap.read()
    if not ret:
        continue
 
    frame = cv2.resize(frame, (OUTPUT_W, OUTPUT_H))
 
    # Kirim ke inference thread (non-blocking)
    if not frame_queue.full():
        frame_queue.put(frame.copy())
 
    # Ambil hasil inference kalau ada (non-blocking)
    try:
        inf_frame, result = result_queue.get_nowait()
        detections = roboflow_to_detections(result)
 
        persons = detections[detections.class_id == 1]   # player + goalkeeper
        balls   = detections[detections.class_id == 0]   # ball
        # class_id == 2 (referee) otomatis diabaikan
 
        persons      = tracker.update_with_detections(persons)
        ball_carrier = find_ball_carrier(persons, balls)
 
        annotated = inf_frame.copy()
 
        # Gambar bola
        for xyxy in balls.xyxy:
            cx = int((xyxy[0] + xyxy[2]) / 2)
            cy = int((xyxy[1] + xyxy[3]) / 2)
            cv2.circle(annotated, (cx, cy), 10, (0, 220, 255), 2)
 
        # Indikator ball carrier saja
        if ball_carrier is not None:
            annotated = ellipse_annotator.annotate(annotated, ball_carrier)
            annotated = triangle_annotator.annotate(annotated, ball_carrier)
 
        last_annotated = annotated
 
    except queue.Empty:
        pass
 
    display = last_annotated if last_annotated is not None else frame
    cv2.imshow("Football Overlay", display)
 
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("f"):
        prop = cv2.getWindowProperty("Football Overlay", cv2.WND_PROP_FULLSCREEN)
        new  = cv2.WINDOW_NORMAL if prop == cv2.WINDOW_FULLSCREEN else cv2.WINDOW_FULLSCREEN
        cv2.setWindowProperty("Football Overlay", cv2.WND_PROP_FULLSCREEN, new)
 
stop_event.set()
cap.release()
cv2.destroyAllWindows()
print("✅ Selesai.")