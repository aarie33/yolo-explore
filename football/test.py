# import cv2

# for i in range(5):
#     cap = cv2.VideoCapture(i)
#     if cap.isOpened():
#         print(f"Device {i}: tersedia")
#         cap.release()
#     else:
#         print(f"Device {i}: tidak ada")

# import time
# from inference_sdk import InferenceHTTPClient
# import cv2
# import numpy as np

# CLIENT = InferenceHTTPClient(
#     api_url="https://serverless.roboflow.com",
#     api_key="xxxx",
# )

# # Buat dummy frame
# dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
# cv2.imwrite("/tmp/rf_frame.jpg", dummy)

# for i in range(5):
#     start = time.time()
#     CLIENT.infer("/tmp/rf_frame.jpg", model_id="football-players-detection-3zvbc/20")
#     elapsed = time.time() - start
#     print(f"Request {i+1}: {elapsed:.2f}s")

# from huggingface_hub import hf_hub_download

# path = hf_hub_download(
#     repo_id="uisikdag/yolo-v8-football-players-detection",
#     filename="best.pt"
# )
# print("Model tersimpan di:", path)

# import torch
# print(torch.backends.mps.is_available())  # harus True di M1

from huggingface_hub import hf_hub_download
from ultralytics import YOLO

model_path = hf_hub_download(
    repo_id="Adit-jain/soccana",
    filename="Model/weights/best.pt"   # ← ini yang benar
)
model = YOLO(model_path)
print("Model tersimpan di:", model_path)