from fastapi import FastAPI, UploadFile, File, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from ultralytics import YOLO

import shutil
import os
import uuid
import cv2
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
RESULT_DIR = "results"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

app.mount(
    "/results",
    StaticFiles(directory=RESULT_DIR),
    name="results",
)

model = YOLO("best.pt")

# ── Print semua class saat server start ──────────────────────────────────────
print("=" * 60)
print(f"[MODEL] Total classes: {len(model.names)}")
for cid, cname in model.names.items():
    print(f"  [{cid}] {cname}")
print("=" * 60)


PALETTE = [
    (220,  50,  50),
    ( 50, 180, 220),
    ( 50, 200, 100),
    (240, 160,  30),
    (180,  80, 220),
    ( 30, 200, 200),
    (220, 100, 180),
    (100, 220,  80),
    (200, 140,  50),
    ( 80, 120, 220),
]

def get_color(cls_id: int) -> tuple:
    r, g, b = PALETTE[cls_id % len(PALETTE)]
    return (b, g, r)


def draw_rounded_rect(img, x1, y1, x2, y2, color, thickness, r=12):
    w, h = x2 - x1, y2 - y1
    if w < r * 2 or h < r * 2:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        return
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness)
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r),  90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r),   0, 0, 90, color, thickness)


def draw_corner_brackets(img, x1, y1, x2, y2, color, thickness):
    arm = max(12, min((x2 - x1), (y2 - y1)) // 6)
    pts = [
        ((x1, y1 + arm), (x1, y1), (x1 + arm, y1)),
        ((x2 - arm, y1), (x2, y1), (x2, y1 + arm)),
        ((x1, y2 - arm), (x1, y2), (x1 + arm, y2)),
        ((x2 - arm, y2), (x2, y2), (x2, y2 - arm)),
    ]
    for p0, p1, p2 in pts:
        cv2.line(img, p0, p1, color, thickness, cv2.LINE_AA)
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


def draw_detection(img, x1, y1, x2, y2, label: str, conf: float, color: tuple):
    h_img, w_img = img.shape[:2]
    thickness  = max(2, int(min(h_img, w_img) * 0.003))
    font       = cv2.FONT_HERSHEY_DUPLEX
    font_scale = max(0.45, min(h_img, w_img) * 0.001)

    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, 0.08, img, 0.92, 0, img)

    draw_rounded_rect(img, x1, y1, x2, y2, (20, 20, 20), thickness + 2, r=10)
    draw_rounded_rect(img, x1, y1, x2, y2, color, thickness, r=10)

    bracket_thickness = thickness + 2
    draw_corner_brackets(img, x1, y1, x2, y2, (255, 255, 255), bracket_thickness + 1)
    draw_corner_brackets(img, x1, y1, x2, y2, color, bracket_thickness)

    (tw, th), _ = cv2.getTextSize(label, font, font_scale, 1)
    pad_x, pad_y = 8, 5
    pill_h = th + pad_y * 2
    pill_w = tw + pad_x * 2
    lx1 = x1
    ly1 = max(y1 - pill_h - 2, 0)
    lx2 = x1 + pill_w
    ly2 = ly1 + pill_h

    cv2.rectangle(img, (lx1, ly1), (lx2, ly2), color, -1, cv2.LINE_AA)
    cv2.rectangle(img, (lx1, ly1), (lx2, ly2), (0, 0, 0), 1, cv2.LINE_AA)
    tx, ty = lx1 + pad_x, ly2 - pad_y
    cv2.putText(img, label, (tx + 1, ty + 1), font, font_scale, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, label, (tx,     ty    ), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

    bar_h      = max(4, int(min(x2 - x1, y2 - y1) * 0.04))
    bar_margin = thickness + 4
    bar_x1     = x1 + bar_margin
    bar_x2     = x2 - bar_margin
    bar_y2     = y2 - bar_margin
    bar_y1     = bar_y2 - bar_h
    if bar_x2 > bar_x1 + 10 and bar_y1 > y1:
        bar_fill = int((bar_x2 - bar_x1) * conf)
        cv2.rectangle(img, (bar_x1, bar_y1), (bar_x2, bar_y2), (40, 40, 40), -1, cv2.LINE_AA)
        if bar_fill > 0:
            cv2.rectangle(img, (bar_x1, bar_y1), (bar_x1 + bar_fill, bar_y2), color, -1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
# /debug  — lihat semua raw output model, gunakan untuk diagnosa
# ─────────────────────────────────────────────────────────────────────────────
@app.post("/debug")
async def debug_predict(file: UploadFile = File(...)):
    """
    Kirim gambar ke sini, response berisi SEMUA box mentah dari model
    (conf > 0.01, NMS sangat longgar) beserta semua nama class.
    Gunakan untuk cek apakah model memang detect multi-objek atau tidak.
    """
    unique_name = f"dbg_{uuid.uuid4()}.jpg"
    upload_path = os.path.join(UPLOAD_DIR, unique_name)
    with open(upload_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    results = model.predict(
        source=upload_path,
        conf=0.01,
        iou=0.9,
        imgsz=640,
        agnostic_nms=False,
        save=False,
        verbose=True,
    )[0]

    raw_boxes = []
    for box in results.boxes:
        cls_id     = int(box.cls[0])
        conf       = float(box.conf[0])
        class_name = model.names[cls_id]
        x1, y1, x2, y2 = [round(v, 1) for v in box.xyxy[0].tolist()]
        raw_boxes.append({
            "class_id":   cls_id,
            "class_name": class_name,
            "confidence": round(conf * 100, 2),
            "bbox":       [x1, y1, x2, y2],
        })

    print(f"\n[DEBUG] Total raw boxes: {len(raw_boxes)}")
    for b in raw_boxes:
        print(f"  {b['class_name']} ({b['class_id']}) — {b['confidence']}% — {b['bbox']}")

    return {
        "model_classes":   model.names,
        "total_raw_boxes": len(raw_boxes),
        "raw_boxes":       raw_boxes,
        "hint": (
            "Kalau total_raw_boxes tetap 1, masalah ada di MODEL (training data / jumlah class). "
            "Kalau > 1 tapi /predict cuma return 1, masalah ada di NMS / conf threshold."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# /predict  — endpoint produksi
# ─────────────────────────────────────────────────────────────────────────────
@app.post("/predict")
async def predict(
    request: Request,
    file: UploadFile = File(...),
    conf_threshold: float = 0.25,
):
    unique_name = f"{uuid.uuid4()}.jpg"
    upload_path = os.path.join(UPLOAD_DIR, unique_name)
    with open(upload_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    results = model.predict(
        source=upload_path,
        conf=conf_threshold,
        iou=0.45,
        imgsz=640,
        agnostic_nms=False,   # False = NMS per-class, PENTING untuk multi-penyakit
        save=False,
        verbose=True,
    )[0]

    print(f"\n[PREDICT] conf={conf_threshold}, boxes={len(results.boxes)}")
    for box in results.boxes:
        print(f"  [{model.names[int(box.cls[0])]}] {float(box.conf[0]):.3f}")

    img = cv2.imread(upload_path)
    if img is None:
        return {"error": "Gambar tidak bisa dibaca"}

    h, w = img.shape[:2]
    if max(h, w) < 640:
        scale = 640 / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    orig_h, orig_w = img.shape[:2]
    scale_x = orig_w / results.orig_shape[1]
    scale_y = orig_h / results.orig_shape[0]

    detections = []
    for box in results.boxes:
        cls_id     = int(box.cls[0])
        conf       = float(box.conf[0])
        class_name = model.names[cls_id]

        x1, y1, x2, y2 = box.xyxy[0].tolist()
        x1 = max(0, min(int(x1 * scale_x), orig_w - 1))
        y1 = max(0, min(int(y1 * scale_y), orig_h - 1))
        x2 = max(0, min(int(x2 * scale_x), orig_w - 1))
        y2 = max(0, min(int(y2 * scale_y), orig_h - 1))

        color = get_color(cls_id)
        label = f"{class_name}  {conf * 100:.1f}%"
        draw_detection(img, x1, y1, x2, y2, label, conf, color)

        detections.append({
            "class":      class_name,
            "confidence": round(conf * 100, 2),
            "bbox":       [x1, y1, x2, y2],
        })

    result_path = os.path.join(RESULT_DIR, unique_name)
    cv2.imwrite(result_path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])

    return {
        "total_detections": len(detections),
        "detections":       detections,
        "image_url":        f"{request.base_url}results/{unique_name}",
    }