"""FastAPI uçları (CONTRACT §5). Çalıştırma: backend/ içinden
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
"""
from __future__ import annotations

import secrets
import shutil
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app import config, pipeline


@asynccontextmanager
async def lifespan(_app: FastAPI):
    pipeline.warmup()
    yield


app = FastAPI(title="3D Nose Simulation", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _new_job_dir() -> Path:
    job_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
    return config.OUTPUTS / job_id


def _save_inputs(job_dir: Path, files: dict[str, UploadFile | None]) -> dict[str, Path]:
    in_dir = job_dir / "input"
    in_dir.mkdir(parents=True, exist_ok=True)
    saved = {}
    for name, f in files.items():
        if f is None or not f.filename:
            continue
        ext = Path(f.filename).suffix.lower() or ".jpg"
        path = in_dir / f"{name}{ext}"
        with path.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        saved[name] = path
    return saved


@app.get("/api/health")
def health():
    return {"ok": True, "flame_ready": config.flame_ready(), "vggt": "vggt" in pipeline._MODELS}


@app.post("/api/check")
def check(
    front: UploadFile | None = File(None),
    right45: UploadFile | None = File(None),
    left45: UploadFile | None = File(None),
    right90: UploadFile | None = File(None),
    left90: UploadFile | None = File(None),
    top: UploadFile | None = File(None),
    bottom: UploadFile | None = File(None),
):
    from core import photo_check

    job_dir = _new_job_dir()
    inputs = _save_inputs(job_dir, dict(front=front, right45=right45, left45=left45, right90=right90, left90=left90,
                                        top=top, bottom=bottom))
    try:
        return photo_check.check_all(inputs, pipeline._MODELS.get("landmarker"))
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)  # kontrol için yüklenen fotoğraf saklanmaz


@app.post("/api/classify")
def classify(photos: list[UploadFile] = File(...), free: str = Form("")):
    """Toplu seçilen fotoğrafların açısını tahmin eder ve boş açılara yerleştirir (core/view_guess.py).
    free: virgülle boş açı adları (boşsa hepsi). Dönüş: {"views": [ad|None, ...], "measures": [...]} (giriş sırasıyla)."""
    from core import landmarks, view_guess

    tmp = _new_job_dir()
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        lm = pipeline._MODELS.get("landmarker") or landmarks.create_landmarker()
        measures = []
        for i, f in enumerate(photos[:12]):
            path = tmp / f"{i}{Path(f.filename or '').suffix.lower() or '.jpg'}"
            with path.open("wb") as out:
                shutil.copyfileobj(f.file, out)
            measures.append(view_guess.measure(path, lm))
        slots = [v for v in free.split(",") if v] or list(view_guess.VIEWS)
        return {"views": view_guess.assign(measures, slots), "measures": measures}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)  # açı tahmini için yüklenen fotoğraf saklanmaz


# def (async değil): FastAPI bunu thread havuzunda çalıştırır, uzun GPU işi sunucuyu kilitlemez.
@app.post("/api/reconstruct")
def reconstruct(
    front: UploadFile = File(...),
    right45: UploadFile = File(...),
    left45: UploadFile = File(...),
    right90: UploadFile | None = File(None),
    left90: UploadFile | None = File(None),
    top: UploadFile | None = File(None),
    bottom: UploadFile | None = File(None),
    video: UploadFile | None = File(None),
):
    job_dir = _new_job_dir()
    inputs = _save_inputs(
        job_dir, dict(front=front, right45=right45, left45=left45, right90=right90, left90=left90,
                      top=top, bottom=bottom, video=video)
    )
    try:
        return pipeline.run(job_dir, inputs).to_json()
    except pipeline.PhotoError as e:
        raise HTTPException(status_code=422, detail=e.detail) from e


app.mount("/api/files", StaticFiles(directory=config.OUTPUTS), name="files")
