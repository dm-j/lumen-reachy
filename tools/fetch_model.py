"""Fetch the models for recognition on the robot (not kept in git), checked against its hash. Run once: python tools/fetch_model.py"""
import hashlib
import sys
import urllib.request
from pathlib import Path

ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models/"
MODELS = {  # file name: (where from, sha256)
    "yolox_nano.onnx": ("https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx",
                        "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"),
    "faces.onnx": (ZOO + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
                   "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "face_id.onnx": (ZOO + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
                     "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
}
folder = Path(__file__).resolve().parents[1] / "models"
folder.mkdir(exist_ok=True)
for name, (url, sha256) in MODELS.items():
    data = urllib.request.urlopen(url, timeout=120).read()
    if hashlib.sha256(data).hexdigest() != sha256:
        sys.exit(f"{name}: the download does not have the expected hash; nothing written for it")
    (folder / name).write_bytes(data)
    print("written", folder / name)
