import os
from collections import Counter
from itertools import combinations
import cv2
import torch
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / smaller if smaller else 0


def add_tracking(clip_path, accident_at):
    model = YOLO(os.path.join(BASE_DIR, "yolo26m.pt"))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cap = cv2.VideoCapture(clip_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    # 1. detect and track vehicles
    frames, boxes, types = [], [], {}
    while True:
        ok, img = cap.read()
        if not ok:
            break
        r = model.track(img, persist=True, tracker="bytetrack.yaml",
                        classes=[1, 2, 3, 5, 7], device=device, verbose=False)[0]
        found = {}
        if r.boxes.id is not None:
            for i, c, xy in zip(r.boxes.id.tolist(), r.boxes.cls.tolist(), r.boxes.xyxy.tolist()):
                found[int(i)] = [int(v) for v in xy]
                types.setdefault(int(i), []).append(model.names[int(c)])
        frames.append(img)
        boxes.append(found)
    cap.release()

    keep = {i: Counter(t).most_common(1)[0][0] for i, t in types.items() if len(t) >= fps / 2}

    # 2. sudden change in a vehicle's movement
    k = max(int(fps / 2), 1)

    def change(i, f):
        if f - k < 0 or f + k >= len(boxes) or not all(i in boxes[x] for x in (f - k, f, f + k)):
            return 0
        a, b, c = boxes[f - k][i], boxes[f][i], boxes[f + k][i]
        dx = (c[0] + c[2] - 2 * (b[0] + b[2]) + a[0] + a[2]) / 2
        dy = (c[1] + c[3] - 2 * (b[1] + b[3]) + a[1] + a[3]) / 2
        size = ((b[2] - b[0]) * (b[3] - b[1])) ** 0.5
        return (dx * dx + dy * dy) ** 0.5 / size if size else 0

    # 3. overlapping pairs where both changed sharply
    pairs = []
    start = max(int((accident_at - 1) * fps), 0)
    end = min(int((accident_at + 1) * fps), len(boxes))
    for f in range(start, end):
        for a, b in combinations([i for i in boxes[f] if i in keep], 2):
            if overlap(boxes[f][a], boxes[f][b]) > 0.1:
                strength = min(change(a, f), change(b, f))
                if strength > 0.25:
                    pairs.append((strength, a, b))

    involved = set()
    for strength, a, b in sorted(pairs, reverse=True):
        if not involved or a in involved or b in involved:
            involved.update([a, b])

    # 4. draw boxes: red = possibly involved, green = others
    out_path = clip_path.replace(".mp4", "_tracked.mp4")
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
    for img, found in zip(frames, boxes):
        for i, (x1, y1, x2, y2) in found.items():
            if i in keep:
                color = (0, 0, 255) if i in involved else (0, 255, 0)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img, f"ID {i} {keep[i]}", (x1, max(y1 - 6, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        out.write(img)
    out.release()

    return out_path, [{"id": i, "type": keep[i]} for i in sorted(involved)]