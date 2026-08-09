import cv2
import numpy as np
import supervision as sv
import threading
import queue
import time
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
from collections import deque
import torch

# ── Config ──────────────────────────────────────────────
OBS_DEVICE_IDX = 0
OUTPUT_W       = 1280
OUTPUT_H       = 720
INFER_EVERY_N  = 1

CLASS_PLAYER   = 0
CLASS_BALL     = 1

MAX_BALL_DISTANCE   = 80    # ← turun dari 150 → lebih ketat, kurangi false carrier

CONF_PLAYER         = 0.35
CONF_BALL           = 0.50
BALL_MAX_W          = 80
BALL_MAX_H          = 80
BALL_MIN_W          = 4
BALL_MIN_H          = 4
BALL_CONFIRM_FRAMES = 2
BALL_MAX_JUMP_PX    = 150   # lompatan posisi bola maksimum antar frame inferensi sebelum streak confirm di-reset (anti false-positive di lokasi acak)

# Hysteresis indikator ball carrier: butuh N frame inferensi berturut-turut pemain
# lain lebih dekat ke bola sebelum indikator benar-benar pindah. Mencegah flicker saat duel.
CARRIER_SWITCH_FRAMES = 3

# ── Smoothing config ─────────────────────────────────────
# Seberapa cepat posisi indikator mengejar posisi deteksi baru (0-1).
# Rendah = lebih smooth tapi lebih lag. Tinggi = lebih responsif tapi lebih patah.
# Mulai dari 0.25, naikkan kalau terlalu "float", turunkan kalau masih patah.
LERP_SPEED          = 0.25

# Jarak minimum pergerakan (pixel) sebelum posisi di-update.
# Mencegah jitter kecil-kecil saat pemain diam.
MIN_MOVE_PX         = 3
# ────────────────────────────────────────────────────────

print("⏳ Loading model...")
model_path = hf_hub_download(repo_id="Adit-jain/soccana", filename="Model/weights/best.pt")
model = YOLO(model_path)
model.overrides["conf"]         = CONF_PLAYER
model.overrides["iou"]          = 0.45
model.overrides["agnostic_nms"] = False
model.overrides["max_det"]      = 300
model.overrides["imgsz"]        = 1280

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"🖥  Using device: {device}")

triangle_annotator = sv.TriangleAnnotator(
    color=sv.Color.from_hex("#00FF00"),
    base=24, height=20,
    position=sv.Position.TOP_CENTER,
)
ellipse_annotator = sv.EllipseAnnotator(
    color=sv.Color.from_hex("#00FF00"),
    thickness=2, start_angle=-45, end_angle=235,
)

try:
    tracker = sv.ByteTrack()
except Exception:
    tracker = None
    print("⚠️  ByteTrack tidak bisa diinisialisasi")

latest_result_lock = threading.Lock()
latest_result      = None
stop_event         = threading.Event()
inf_times          = deque(maxlen=30)
frame_counter      = 0
infer_queue        = queue.Queue(maxsize=1)


# ── Smooth position tracker per player ───────────────────
# Ini inti dari "FIFA-like smoothness":
# Setiap tracker_id punya posisi "smooth" yang diinterpolasi setiap frame render
# menggunakan LERP (linear interpolation), bukan hanya di-update saat ada inferensi baru.
#
# Cara kerja:
#   - Saat inferensi baru masuk → set "target" posisi
#   - Setiap frame render → posisi smooth bergerak menuju target sebesar LERP_SPEED
#   - Hasilnya: gerakan terlihat kontinu 30fps, bukan patah-patah 6fps
class SmoothTracker:
    def __init__(self, lerp_speed=0.25, min_move=3.0, max_age_frames=10):
        # tracker_id → {"smooth_xyxy": array, "target_xyxy": array, "age": int}
        self._tracks: dict[int, dict] = {}
        self.lerp     = lerp_speed
        self.min_move = min_move
        self.max_age  = max_age_frames   # hapus track kalau tidak update N frame

    def update_targets(self, persons: sv.Detections):
        """Dipanggil saat ada hasil inferensi baru. Set target posisi."""
        if persons.tracker_id is None:
            return
        seen_ids = set()
        for i, tid in enumerate(persons.tracker_id):
            if tid is None:
                continue
            tid = int(tid)
            seen_ids.add(tid)
            target = persons.xyxy[i].copy().astype(float)

            if tid not in self._tracks:
                # Track baru: langsung set smooth = target (tidak interpolasi dari nol)
                self._tracks[tid] = {
                    "smooth": target.copy(),
                    "target": target.copy(),
                    "age":    0,
                }
            else:
                self._tracks[tid]["target"] = target
                self._tracks[tid]["age"]    = 0

        # Tandai track yang tidak terlihat
        for tid in list(self._tracks.keys()):
            if tid not in seen_ids:
                self._tracks[tid]["age"] += 1
                if self._tracks[tid]["age"] > self.max_age:
                    del self._tracks[tid]

    def step(self):
        """
        Dipanggil setiap frame render.
        Gerakkan smooth position menuju target dengan LERP.
        """
        for tid, track in self._tracks.items():
            s = track["smooth"]
            t = track["target"]
            diff = t - s
            # Jangan gerak kalau sudah sangat dekat (kurangi jitter)
            if np.linalg.norm(diff) < self.min_move:
                continue
            track["smooth"] = s + diff * self.lerp

    def get_smooth_detections(self, persons: sv.Detections) -> sv.Detections:
        """
        Return Detections baru dengan xyxy dari posisi smooth,
        bukan posisi raw dari inferensi.
        """
        if persons.tracker_id is None or len(persons) == 0:
            return persons

        smooth_xyxy = persons.xyxy.copy().astype(float)
        for i, tid in enumerate(persons.tracker_id):
            if tid is None:
                continue
            tid = int(tid)
            if tid in self._tracks:
                smooth_xyxy[i] = self._tracks[tid]["smooth"]

        try:
            return sv.Detections(
                xyxy=smooth_xyxy,
                class_id=persons.class_id,
                confidence=persons.confidence,
                tracker_id=persons.tracker_id,
            )
        except Exception as e:
            print(f"⚠️  SmoothTracker build error: {e}")
            return persons

    def get_smooth_xyxy(self, tid: int):
        if tid in self._tracks:
            return self._tracks[tid]["smooth"]
        return None


smooth_tracker = SmoothTracker(
    lerp_speed=LERP_SPEED,
    min_move=MIN_MOVE_PX,
)


# ── Ball streak tracker ───────────────────────────────────
class BallTracker:
    """
    Menyaring deteksi bola yang tidak konsisten:
      - Kalau ada >1 kandidat, pilih yang paling dekat ke posisi terakhir (kalau ada
        histori), atau yang confidence-nya tertinggi (kalau belum ada histori).
      - Kalau kandidat terpilih melompat terlalu jauh dari posisi terakhir, anggap
        itu kandidat baru (bukan lanjutan bola yang sama) dan reset streak, supaya
        confirm_frames benar-benar berarti "N frame berturut-turut bola YANG SAMA",
        bukan sekadar "N frame berturut-turut ada sesuatu terdeteksi sebagai bola".
    """
    def __init__(self, confirm_frames=2, max_jump=150.0):
        self.confirm   = confirm_frames
        self.max_jump  = max_jump
        self._streak   = 0
        self._last_pos = None

    def update(self, balls_xyxy: np.ndarray, confidences: np.ndarray = None) -> np.ndarray:
        if len(balls_xyxy) == 0:
            self._streak = max(0, self._streak - 1)
            if self._streak == 0:
                self._last_pos = None
            return np.empty((0, 4))

        centers = np.array([get_center(b) for b in balls_xyxy])

        if len(balls_xyxy) > 1:
            if self._last_pos is not None:
                dists = np.linalg.norm(centers - np.array(self._last_pos), axis=1)
                best  = int(np.argmin(dists))
            elif confidences is not None and len(confidences) == len(balls_xyxy):
                best = int(np.argmax(confidences))
            else:
                best = 0
            balls_xyxy = balls_xyxy[[best]]
            centers    = centers[[best]]

        new_pos = centers[0]

        if self._last_pos is not None:
            jump = np.linalg.norm(new_pos - np.array(self._last_pos))
            if jump > self.max_jump:
                self._streak = 0  # kandidat tidak konsisten -> hitung ulang dari awal

        self._streak += 1
        self._last_pos = new_pos
        return balls_xyxy if self._streak >= self.confirm else np.empty((0, 4))


ball_tracker = BallTracker(confirm_frames=BALL_CONFIRM_FRAMES, max_jump=BALL_MAX_JUMP_PX)


def filter_balls(detections: sv.Detections):
    """Filter kandidat bola berdasarkan ukuran & confidence. Return (xyxy_array, conf_array)."""
    balls = detections[detections.class_id == CLASS_BALL]
    if len(balls) == 0:
        return np.empty((0, 4)), np.empty((0,))
    xyxy_result = []
    conf_result = []
    for i, xyxy in enumerate(balls.xyxy):
        w, h = xyxy[2]-xyxy[0], xyxy[3]-xyxy[1]
        if not (BALL_MIN_W <= w <= BALL_MAX_W and BALL_MIN_H <= h <= BALL_MAX_H):
            continue
        conf = balls.confidence[i] if balls.confidence is not None else 1.0
        if conf < CONF_BALL:
            continue
        xyxy_result.append(xyxy)
        conf_result.append(conf)
    if not xyxy_result:
        return np.empty((0, 4)), np.empty((0,))
    return np.array(xyxy_result), np.array(conf_result)


def get_center(xyxy):
    return np.array([(xyxy[0]+xyxy[2])/2, (xyxy[1]+xyxy[3])/2])


def get_feet_point(xyxy):
    """Titik kaki (bottom-center) — lebih akurat untuk jarak bola-ke-pemain daripada center bbox."""
    return np.array([(xyxy[0]+xyxy[2])/2, xyxy[3]])


def find_nearest_player(persons: sv.Detections, ball_xyxy_list: np.ndarray):
    """
    Return tracker_id pemain yang paling dekat ke bola (jarak diukur dari titik kaki
    pemain, bukan center bbox, karena bola biasanya berada di dekat kaki),
    HANYA kalau jaraknya di bawah MAX_BALL_DISTANCE.
    Kalau bola lambung dan tidak ada pemain dekat → return None.
    """
    if len(ball_xyxy_list) == 0 or len(persons) == 0 or persons.tracker_id is None:
        return None
    ball_center = get_center(ball_xyxy_list[0])
    min_dist, min_idx = float("inf"), -1
    for i, xyxy in enumerate(persons.xyxy):
        dist = np.linalg.norm(ball_center - get_feet_point(xyxy))
        if dist < min_dist:
            min_dist, min_idx = dist, i

    if min_idx < 0 or min_dist > MAX_BALL_DISTANCE:
        return None   # tidak ada pemain cukup dekat → tidak ada carrier

    return int(persons.tracker_id[min_idx])


class CarrierTracker:
    """
    Debounce indikator ball carrier: kalau pemain lain jadi yang terdekat ke bola,
    tunggu `switch_frames` frame inferensi berturut-turut sebelum benar-benar pindah.
    Mencegah indikator flicker antar pemain saat duel/berebut bola.
    Kalau tidak ada pemain dekat sama sekali, carrier langsung dikosongkan (tidak
    sticky) karena itu bukan kasus ambigu — memang tidak ada yang pegang bola.
    """
    def __init__(self, switch_frames=3):
        self.switch_frames      = switch_frames
        self._current           = None
        self._candidate         = None
        self._candidate_streak  = 0

    def update(self, nearest_tid):
        if nearest_tid is None:
            self._current = None
            self._candidate = None
            self._candidate_streak = 0
            return None

        if nearest_tid == self._current:
            self._candidate = None
            self._candidate_streak = 0
            return self._current

        if nearest_tid == self._candidate:
            self._candidate_streak += 1
        else:
            self._candidate = nearest_tid
            self._candidate_streak = 1

        if self._current is None or self._candidate_streak >= self.switch_frames:
            self._current = self._candidate
            self._candidate = None
            self._candidate_streak = 0

        return self._current


carrier_tracker = CarrierTracker(switch_frames=CARRIER_SWITCH_FRAMES)


# ── Inference worker ──────────────────────────────────────
def inference_worker():
    global latest_result
    while not stop_event.is_set():
        try:
            frame_inf, t_sent = infer_queue.get(timeout=1)
        except queue.Empty:
            continue
        try:
            t0      = time.time()
            results = model.predict(frame_inf, verbose=False)[0]
            inf_times.append(time.time() - t0)
            detections = sv.Detections.from_ultralytics(results)
            with latest_result_lock:
                latest_result = (detections, t_sent)
        except Exception as e:
            print(f"⚠️  Inference error: {e}")


# ── Setup capture ─────────────────────────────────────────
cap = cv2.VideoCapture(OBS_DEVICE_IDX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, OUTPUT_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, OUTPUT_H)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("❌ OBS Virtual Camera tidak ditemukan.")
    exit()

print("✅ Model siap | OBS terhubung")
print(f"   LERP_SPEED={LERP_SPEED} | MAX_BALL_DISTANCE={MAX_BALL_DISTANCE}px | "
      f"BALL_CONFIRM_FRAMES={BALL_CONFIRM_FRAMES} | CARRIER_SWITCH_FRAMES={CARRIER_SWITCH_FRAMES}")
print("▶  Tekan 'f' fullscreen, 'q' keluar")

cv2.namedWindow("Football Overlay", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Football Overlay", OUTPUT_W, OUTPUT_H)

worker = threading.Thread(target=inference_worker, daemon=True)
worker.start()

# State
last_persons           = None          # raw detections dari inferensi terakhir
last_balls_xyxy        = np.empty((0, 4))
last_carrier_tid       = None          # tracker_id ball carrier (int atau None)
last_inf_t             = time.time()
last_processed_t_sent  = None          # guard: cegah reprocessing hasil inferensi yang sama

disp_frame_count   = 0
disp_t0            = time.time()

# ── Main loop ─────────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        continue

    now   = time.time()
    frame = cv2.resize(frame, (OUTPUT_W, OUTPUT_H))
    frame_counter += 1

    # Kirim ke inferensi
    if frame_counter % INFER_EVERY_N == 0:
        entry = (frame.copy(), now)
        if infer_queue.full():
            try:
                infer_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            infer_queue.put_nowait(entry)
        except queue.Full:
            pass

    # Ambil hasil inferensi terbaru — HANYA proses kalau ini hasil BARU.
    # Render loop (dibatasi fps kamera) biasanya lebih cepat dari inferensi YOLO,
    # jadi tanpa guard t_sent, detections yang sama akan diproses ulang berkali-kali
    # per siklus render. Itu merusak logika confirm-frame di BallTracker (streak naik
    # padahal bukan frame inferensi baru) dan mendistorsi buffer umur track ByteTrack
    # (yang berbasis hitungan call, bukan waktu nyata) → ID pemain bisa hilang/ganti
    # lebih cepat dari seharusnya.
    with latest_result_lock:
        current = latest_result

    if current is not None:
        detections, t_sent = current

        if t_sent != last_processed_t_sent:
            last_processed_t_sent = t_sent

            persons = detections[detections.class_id == CLASS_PLAYER]

            raw_balls, raw_confs = filter_balls(detections)
            confirmed_balls = ball_tracker.update(raw_balls, raw_confs)

            if tracker is not None:
                try:
                    persons = tracker.update_with_detections(persons)
                except Exception as e:
                    print(f"⚠️  Tracker update error: {e}")

            # Update target posisi di smooth tracker
            smooth_tracker.update_targets(persons)

            nearest_tid      = find_nearest_player(persons, confirmed_balls)
            last_carrier_tid = carrier_tracker.update(nearest_tid)

            last_persons     = persons
            last_balls_xyxy  = confirmed_balls
            last_inf_t       = t_sent

    # ── Step LERP setiap frame render (ini yang bikin smooth) ──
    smooth_tracker.step()

    # ── Render ──
    display = frame.copy()

    if last_persons is not None and len(last_persons) > 0:
        # Ambil posisi smooth
        persons_smooth = smooth_tracker.get_smooth_detections(last_persons)

        # Gambar ellipse + segitiga hanya di ball carrier
        if last_carrier_tid is not None:
            try:
                if (hasattr(persons_smooth, 'tracker_id')
                        and persons_smooth.tracker_id is not None):
                    mask = persons_smooth.tracker_id == last_carrier_tid
                    if mask.any():
                        carrier_smooth = persons_smooth[mask]
                        display = ellipse_annotator.annotate(display, carrier_smooth)
                        display = triangle_annotator.annotate(display, carrier_smooth)
            except Exception as e:
                print(f"⚠️  Annotate error: {e}")

    # ── FPS ──
    disp_frame_count += 1
    elapsed = time.time() - disp_t0
    lag     = now - last_inf_t

    if elapsed >= 3.0:
        disp_fps = disp_frame_count / elapsed
        inf_fps  = 1.0 / np.mean(inf_times) if inf_times else 0
        inf_ms   = np.mean(inf_times) * 1000 if inf_times else 0
        print(f"📊 Display: {disp_fps:.1f}fps | Inf: {inf_fps:.1f}fps | Lag: {lag*1000:.0f}ms | Inf: {inf_ms:.0f}ms")
        disp_frame_count = 0
        disp_t0          = time.time()

    cv2.putText(
        display,
        f"FPS: {disp_frame_count / max(elapsed, 0.001):.1f}  lag:{lag*1000:.0f}ms",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
    )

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