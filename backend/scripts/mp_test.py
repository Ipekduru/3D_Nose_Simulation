"""MediaPipe testi: 478 nokta, baş açısı (yaw), iris ölçeği, bulanıklık.

Kullanım (backend/ içinden):
    py -3.11 -m scripts.mp_test ..\\data\\test\\on.jpg ..\\data\\test\\sag.jpg ..\\data\\test\\sol.jpg
Noktaları çizilmiş görüntüler outputs/mp_test/ altına yazılır (git'e girmez).
"""
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")   # MediaPipe log kalabalığını azalt

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT / "assets" / "mediapipe" / "face_landmarker.task"
OUT = ROOT / "outputs" / "mp_test"
IRIS_MM = 11.7


def main(paths):
    OUT.mkdir(parents=True, exist_ok=True)
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(TASK)),
        output_facial_transformation_matrixes=True,
        num_faces=2,
    ))
    print("mediapipe", mp.__version__)

    for path in paths:
        rgb = np.ascontiguousarray(np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB")))
        h, w = rgb.shape[:2]
        t0 = time.perf_counter()
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        ms = (time.perf_counter() - t0) * 1000

        print(f"\n=== {Path(path).name}  ({w}x{h})  {ms:.0f} ms")
        if not res.face_landmarks:
            print("  YÜZ BULUNAMADI")
            continue
        pts = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]])
        print(f"  yüz sayısı {len(res.face_landmarks)} | nokta sayısı {len(pts)} (478 olmalı)")

        R = np.array(res.facial_transformation_matrixes[0])[:3, :3]
        yaw = math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0]))))
        pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
        roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        print(f"  yaw {yaw:+.1f}°  pitch {pitch:+.1f}°  roll {roll:+.1f}°")

        iris_a = np.linalg.norm(pts[469] - pts[471])
        iris_b = np.linalg.norm(pts[474] - pts[476])
        print(f"  iris çapı {iris_a:.1f} / {iris_b:.1f} px -> {(iris_a + iris_b) / 2 / IRIS_MM:.2f} px/mm")

        face_w = pts[:, 0].max() - pts[:, 0].min()
        blur = cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()
        print(f"  yüz genişliği kadrajın %{100 * face_w / w:.0f}'i | netlik (Laplacian var.) {blur:.0f}")

        out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        r = max(1, w // 600)
        for x, y in pts[:468]:
            cv2.circle(out, (int(x), int(y)), r, (0, 255, 0), -1)
        for x, y in pts[468:]:
            cv2.circle(out, (int(x), int(y)), r * 2, (0, 0, 255), -1)
        cv2.circle(out, (int(pts[4][0]), int(pts[4][1])), r * 4, (255, 0, 0), -1)   # burun ucu
        cv2.putText(out, f"yaw {yaw:+.0f}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, w / 600, (0, 0, 255), max(2, r * 2))
        dst = OUT / f"{Path(path).stem}_noktalar.jpg"
        cv2.imwrite(str(dst), out)
        print(f"  çizim: {dst}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Kullanım: py -3.11 -m scripts.mp_test <foto1> [foto2 ...]")
    main(sys.argv[1:])
