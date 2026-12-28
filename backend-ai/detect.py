import os
import sys
import json
from datetime import datetime
from track import add_tracking

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import cv2
import numpy as np
import torch
from torchvision.models.video import r2plus1d_18

# Settings
THRESHOLD = 0.7
STEP = 0.2
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLIPS_DIR = os.path.join(BASE_DIR, "clips")
MODEL_PATH = os.path.join(BASE_DIR, "accident_model_v3_epoch3.pt")

if len(sys.argv) < 3:
    sys.exit("Usage: python3 detect.py video.mp4 'Location'")

video_path = sys.argv[1]
location = sys.argv[2]

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Device:", device)

# 1. Load model
model = r2plus1d_18(weights=None)
model.fc = torch.nn.Linear(512, 1)

checkpoint = torch.load(MODEL_PATH, map_location="cpu")
state_dict = (
    checkpoint["model_state_dict"]
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
    else checkpoint
)
model.load_state_dict(state_dict)
model.to(device).eval()

# 2. Normalization
mean = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
std = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)

# 3. Read video
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    sys.exit("Could not open video. Check the file name.")

frames = []
small = []

while True:
    ok, img = cap.read()
    if not ok:
        break
    frames.append(img)
    small.append(cv2.cvtColor(cv2.resize(img, (112, 112)), cv2.COLOR_BGR2RGB))

cap.release()

if not frames:
    sys.exit("Could not read video")

duration = len(frames) / fps
print("Video duration:", round(duration, 2), "seconds")


# 4. Score one 2-second clip
def predict(start_time):
    ids = [
        min(int((start_time + o) * fps), len(frames) - 1)
        for o in np.linspace(0, 1.95, 16)
    ]
    clip = torch.from_numpy(np.stack([small[i] for i in ids])).permute(3, 0, 1, 2).float() / 255
    x = ((clip - mean) / std).unsqueeze(0).to(device)

    with torch.no_grad():
        return torch.sigmoid(model(x)).item()


# 5. Check the video piece by piece
results = []

for s in np.arange(0, max(duration - 2, 0) + 0.001, STEP):
    score = predict(s)
    results.append((s, score))
    print(f"{s + 1.0:.1f}s | Score: {score:.3f}")

    # stop once the first group above the threshold has ended
    if score < THRESHOLD and any(sc >= THRESHOLD for _, sc in results):
        break

# 6. Find the first group above the threshold, then its peak
i = next((k for k, (_, sc) in enumerate(results) if sc >= THRESHOLD), None)
result = {"accident": i is not None, "location": location}

if i is not None:
    j = i
    while j + 1 < len(results) and results[j + 1][1] >= THRESHOLD:
        j += 1
    start_time, peak_score = max(results[i:j + 1], key=lambda r: r[1])
    estimated_time = start_time + 1.0

    # 7. Save the clip with a unique name
    os.makedirs(CLIPS_DIR, exist_ok=True)
    name = f"accident_{datetime.now():%Y%m%d_%H%M%S_%f}.mp4"
    clip_path = os.path.join(CLIPS_DIR, name)

    clip_start = max(int((estimated_time - 5) * fps), 0)
    clip_end = min(int((estimated_time + 5) * fps), len(frames))
    h, w = frames[0].shape[:2]

    out = cv2.VideoWriter(clip_path, cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
    if not out.isOpened():
        sys.exit("Could not create the clip with avc1")
    for frame in frames[clip_start:clip_end]:
        out.write(frame)
    out.release()

    result["time"] = round(float(estimated_time), 1)
    result["score"] = round(peak_score, 3)
    result["clip"] = f"clips/{name}"
    tracked, vehicles = add_tracking(clip_path, estimated_time - clip_start / fps)
    os.replace(tracked, clip_path)
    result.update(involved_vehicles=vehicles, involved_count=len(vehicles))

# 8. Save the result for the web app
result["video"] = os.path.basename(video_path)

if i is not None:
    run_name = os.path.splitext(name)[0]
else:
    run_name = f"no_accident_{datetime.now():%Y%m%d_%H%M%S_%f}"

results_dir = os.path.join(BASE_DIR, "results")
os.makedirs(results_dir, exist_ok=True)

with open(os.path.join(results_dir, f"{run_name}.json"), "w") as file:
    json.dump(result, file)
print(json.dumps(result))