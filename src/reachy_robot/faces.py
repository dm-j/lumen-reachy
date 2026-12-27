"""Finding and naming faces on the robot: YuNet and SFace from the OpenCV model zoo, run without OpenCV.

Known faces are read from `<folder>/<name>/*.json`, the network detector's gallery format (`{"model": "sface_2021dec", "vector": [...]}`);
only those files are needed, not the pictures.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MODEL = "sface_2021dec"
SIDE = 640  # YuNet's fixed input
MIN_CONF, IOU = 0.8, 0.3
MATCH = 0.40  # cosine similarity, the network detector's threshold
SMALLEST = 1 / 30  # of the picture's width: a smaller face is found but not named
MOST = 5  # faces named in one picture: each costs as much as finding them all
# Where the eyes, nose and mouth corners belong in SFace's 112x112 input.
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]])


def similarity(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(matrix, shift) of the turn, scale and move that best takes `src` points onto `dst`."""
    a, b = src - src.mean(0), dst - dst.mean(0)
    u, s, vt = np.linalg.svd(b.T @ a / len(src))
    flip = np.diag([1.0, np.sign(np.linalg.det(u @ vt))])
    m = u @ flip @ vt * (s @ np.diag(flip) / a.var(0).sum())
    return m, dst.mean(0) - m @ src.mean(0)


def align(bgr: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The face cut out, turned and sized the way SFace expects it (bilinear)."""
    m, shift = similarity(points, TEMPLATE)
    y, x = np.mgrid[0:112, 0:112]
    at = (np.stack((x, y), -1) - shift) @ np.linalg.inv(m).T
    h, w = bgr.shape[:2]
    px, py = at[..., 0].clip(0, w - 1.001), at[..., 1].clip(0, h - 1.001)
    x0, y0 = px.astype(int), py.astype(int)
    fx, fy = (px - x0)[..., None], (py - y0)[..., None]
    top = bgr[y0, x0] * (1 - fx) + bgr[y0, x0 + 1] * fx
    low = bgr[y0 + 1, x0] * (1 - fx) + bgr[y0 + 1, x0 + 1] * fx
    return (top * (1 - fy) + low * fy).astype(np.float32)


def decode(out: dict, scale: float) -> list[dict]:
    """[{box, conf, points}] in the picture's pixels from YuNet's outputs, most confident first."""
    found: list[dict] = []
    for stride in (8, 16, 32):
        cols = SIDE // stride
        conf = np.sqrt(out[f"cls_{stride}"][0, :, 0].clip(0, 1) * out[f"obj_{stride}"][0, :, 0].clip(0, 1))
        for i in np.flatnonzero(conf >= MIN_CONF):
            cell = np.array((i % cols, i // cols))
            box = out[f"bbox_{stride}"][0, i]
            centre, size = (cell + box[:2]) * stride, np.exp(box[2:]) * stride
            points = (out[f"kps_{stride}"][0, i].reshape(5, 2) + cell) * stride
            found.append({"box": [float(v) for v in np.concatenate((centre - size / 2, centre + size / 2)) / scale],
                          "conf": float(conf[i]), "points": points / scale})
    kept: list[dict] = []
    for f in sorted(found, key=lambda f: -f["conf"]):
        if not any(_overlap(f["box"], k["box"]) > IOU for k in kept):
            kept.append(f)
    return kept


def _overlap(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(0.0, w) * max(0.0, h)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def gallery(folder: Path) -> dict[str, np.ndarray]:
    """name -> its sample vectors, one per row."""
    out = {}
    for person in sorted(folder.glob("*")):
        rows = []
        for f in person.glob("*.json"):
            try:
                record = json.loads(f.read_text(encoding="utf-8"))
                if record.get("model", MODEL) == MODEL:
                    v = np.asarray(record["vector"], np.float32)
                    rows.append(v / (np.linalg.norm(v) or 1.0))
            except (OSError, ValueError, KeyError):
                continue
        if rows:
            out[person.name] = np.stack(rows)
    return out


def name_them(vectors: list, known: dict[str, np.ndarray]) -> list:
    """A name (or None) for each face's vector; each person at most once, the best match winning."""
    scores = sorted(((float((rows @ v).max()), i, name) for i, v in enumerate(vectors) if v is not None for name, rows in known.items()),
                    reverse=True)
    names: list = [None] * len(vectors)
    used: set = set()
    for score, i, name in scores:
        if score >= MATCH and names[i] is None and name not in used:
            names[i] = name
            used.add(name)
    return names


class Faces:
    def __init__(self, models: Path, people: Path, threads: int = 2) -> None:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.log_severity_level = 3  # the SFace file makes it warn about dozens of its weights
        load = lambda name: onnxruntime.InferenceSession(str(models / name), options, providers=["CPUExecutionProvider"])
        self.finder, self.recogniser = load("faces.onnx"), load("face_id.onnx")
        self.people = gallery(people)

    def find(self, bgr: np.ndarray) -> list[dict]:
        """[{box, conf, name}] in the picture's pixels."""
        from .onboard import letterbox

        x, scale = letterbox(bgr, SIDE, pad=0)
        names = [o.name for o in self.finder.get_outputs()]
        found = decode(dict(zip(names, self.finder.run(names, {self.finder.get_inputs()[0].name: x}))), scale)
        vectors = [None] * len(found)
        if self.people:
            for i, f in enumerate(found[:MOST]):
                if f["box"][2] - f["box"][0] >= SMALLEST * bgr.shape[1]:
                    vectors[i] = self.vector(align(bgr, f["points"]))
        return [{"box": f["box"], "conf": f["conf"], "name": n} for f, n in zip(found, name_them(vectors, self.people))]

    def vector(self, face: np.ndarray) -> np.ndarray:
        x = face[:, :, ::-1].transpose(2, 0, 1)[None].copy()  # RGB, 0..255
        v = self.recogniser.run(None, {self.recogniser.get_inputs()[0].name: x})[0].reshape(-1)
        return v / (np.linalg.norm(v) or 1.0)
