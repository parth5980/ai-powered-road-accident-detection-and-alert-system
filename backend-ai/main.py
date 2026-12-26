import json
import os
import shutil
import subprocess
import sys
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOADS = os.path.join(BASE_DIR, "uploads")
CLIPS = os.path.join(BASE_DIR, "clips")
os.makedirs(UPLOADS, exist_ok=True)
os.makedirs(CLIPS, exist_ok=True)

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/clips", StaticFiles(directory=CLIPS), name="clips")


@app.post("/detect")
def detect(video: UploadFile = File(...), location: str = Form(...)):
    ext = os.path.splitext(video.filename)[1] or ".mp4"
    path = os.path.join(UPLOADS, uuid.uuid4().hex + ext)
    with open(path, "wb") as f:
        shutil.copyfileobj(video.file, f)

    run = subprocess.run([sys.executable, os.path.join(BASE_DIR, "detect.py"), path, location],
                         capture_output=True, text=True)
    if run.returncode != 0:
        raise HTTPException(500, run.stderr[-500:])
    return json.loads(run.stdout.strip().splitlines()[-1])