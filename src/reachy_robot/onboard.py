"""Recognition on the robot itself, so people and common things are seen with no network. Takes the camera's BGR pixels.

Two jobs take turns on the processor: things and people (YOLOX-Nano, Apache-2.0, COCO's 80 labels), then faces and their names (`faces`).
A picture that was asked for gets both.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from .faces import Faces

SIDE = 416  # the model's fixed input
MIN_CONF, IOU, MOST = 0.3, 0.45, 30
FACES_GOOD_S, FACES_GOOD_DEG = 2.0, 5.0  # for this long, and while the head has turned less than this, a face still names a person box
LABELS = tuple((
    "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,"
    "horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,"
    "baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,"
    "orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,"
    "cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush").split(","))


def letterbox(bgr: np.ndarray, side: int = SIDE, pad: int = 114) -> tuple[np.ndarray, float]:
    """The picture shrunk into the top left of the model's square, padded grey, and by how much it was shrunk."""
    h, w = bgr.shape[:2]
    scale = min(side / h, side / w)
    H, W = int(h * scale), int(w * scale)
    # Average a few source pixels per output pixel: plain sampling of a large frame loses thin things.
    n = max(1, min(3, int(1 / scale)))
    total = np.zeros((H, W, 3), np.float32)
    for k in range(n):
        rows = ((np.arange(H) + (k + 0.5) / n) / scale).astype(int).clip(0, h - 1)
        cols = ((np.arange(W) + (k + 0.5) / n) / scale).astype(int).clip(0, w - 1)
        total += bgr[rows[:, None], cols]
    canvas = np.full((side, side, 3), pad, np.float32)
    canvas[:H, :W] = total / n
    return canvas.transpose(2, 0, 1)[None], scale


def decode(out: np.ndarray, scale: float, width: int, height: int) -> list[dict]:
    """[{label, conf, box}] in the picture's pixels from the model's raw (anchors, 85), most confident first."""
    grids, strides = [], []
    for stride in (8, 16, 32):
        size = SIDE // stride
        x, y = np.meshgrid(np.arange(size), np.arange(size))
        grids.append(np.stack((x, y), 2).reshape(-1, 2))
        strides.append(np.full((size * size, 1), stride))
    grid, stride = np.concatenate(grids), np.concatenate(strides)
    cls = out[:, 5:].argmax(axis=1)
    conf = out[:, 4] * out[np.arange(len(out)), 5 + cls]
    keep = np.flatnonzero(conf >= MIN_CONF)
    centre = (out[keep, :2] + grid[keep]) * stride[keep]
    size = np.exp(out[keep, 2:4]) * stride[keep]
    boxes = np.concatenate((centre - size / 2, centre + size / 2), axis=1) / scale
    boxes = boxes.clip(0, (width, height, width, height))
    found: list[dict] = []
    for i in np.argsort(-conf[keep]):
        box, label = boxes[i], LABELS[cls[keep[i]]]
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            continue
        if any(f["label"] == label and _overlap(f["box"], box) > IOU for f in found):
            continue
        found.append({"label": label, "conf": round(float(conf[keep[i]]), 3), "box": [float(v) for v in box]})
        if len(found) == MOST:
            break
    return found


def _overlap(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(0.0, w) * max(0.0, h)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def put_names(found: list[dict], faces: list[dict], width: int, height: int) -> list[dict]:
    """`found` with each face's name on the person box it sits in; a face with no person box becomes one, reaching down from the face."""
    out = [dict(d) for d in found]
    for face in faces:
        x0, y0, x1, y1 = face["box"]
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        around = [d for d in out if d["label"] == "person" and not d.get("name")
                  and d["box"][0] <= x <= d["box"][2] and d["box"][1] <= y <= d["box"][1] + 0.6 * (d["box"][3] - d["box"][1])]
        if around:
            best = min(around, key=lambda d: y - d["box"][1])  # the box whose head this most plausibly is
        elif any(d["label"] == "person" and d["box"][0] <= x <= d["box"][2] and d["box"][1] <= y <= d["box"][3] for d in out):
            continue
        else:
            w, h = x1 - x0, y1 - y0
            top = max(0.0, y - 0.5 * h)  # the face a fifth of the way down, which is where following aims
            best = {"label": "person", "conf": round(face["conf"], 3), "box": [max(0.0, x - w), top, min(float(width), x + w), min(float(height), top + 2.5 * h)]}
            out.append(best)
        if face["name"]:
            best["name"] = face["name"]
    return out


def turned(a, b) -> float:
    """Degrees between the "forward" directions of two head rotations."""
    return float(np.degrees(np.arccos(np.clip(sum(a[i][0] * b[i][0] for i in range(3)), -1.0, 1.0))))


class Onboard:
    labels = frozenset(LABELS)

    def __init__(self, model: Path, faces: Optional[Faces] = None, threads: int = 2) -> None:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = onnxruntime.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.faces = faces
        self._faces_turn = False
        self._faces: Optional[tuple] = None  # (faces, head, when)

    def known(self) -> list[str]:
        """Who it can name, in lower case."""
        return [name.lower() for name in self.faces.people] if self.faces else []

    def things(self, bgr: np.ndarray) -> list[dict]:
        x, scale = letterbox(bgr)
        return decode(self.session.run(None, {self.input: x})[0][0], scale, bgr.shape[1], bgr.shape[0])

    def detect(self, bgr: np.ndarray, head, now: float, asked: bool = False) -> Optional[list[dict]]:
        """What is in the picture, or None when this was the faces' turn: their names go on the next answer."""
        if self.faces:
            self._faces_turn = not self._faces_turn
            if asked or self._faces_turn:
                self._faces = (self.faces.find(bgr), head, now)
                if not asked:
                    return None
        found = self.things(bgr)
        if self._faces:
            faces, then, when = self._faces
            if now - when <= FACES_GOOD_S and turned(then, head) <= FACES_GOOD_DEG:
                found = put_names(found, faces, bgr.shape[1], bgr.shape[0])
        return found
