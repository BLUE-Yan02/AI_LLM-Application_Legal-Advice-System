import os
import json
import logging
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

from app.core.config import settings

logger = logging.getLogger(__name__)

VEHICLE_CLASSES = ['Bus', 'Microbus', 'Minivan', 'Sedan', 'SUV', 'Truck']


class DetectionService:
    _instance: Optional['DetectionService'] = None
    _model: Optional[YOLO] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if self._model is not None:
            return
        model_path = settings.YOLO_MODEL_PATH
        model_type = settings.YOLO_MODEL_TYPE
        logger.info(f"Loading YOLO model: {model_path} (type: {model_type})")
        try:
            if model_type == "onnx":
                os.environ["ULTRALYTICS_DISABLE_AUTOINSTALL"] = "1"
            self._model = YOLO(model_path)
            logger.info("YOLO model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise

    def detect_image(self, image_path: str, conf: float = 0.25) -> dict:
        device = "0" if settings.YOLO_MODEL_TYPE == "pt" else "cpu"
        results = self._model.predict(
            source=image_path,
            conf=conf,
            device=device,
            verbose=False
        )

        detections = []
        statistics = {cls: 0 for cls in VEHICLE_CLASSES}

        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for i in range(len(boxes)):
                    cls_id = int(boxes.cls[i].item())
                    cls_name = result.names.get(cls_id, f"class_{cls_id}")
                    confidence = float(boxes.conf[i].item())
                    xyxy = boxes.xyxy[i].tolist()

                    detections.append({
                        "class": cls_name,
                        "confidence": round(confidence, 4),
                        "bbox": {
                            "x1": round(xyxy[0], 1),
                            "y1": round(xyxy[1], 1),
                            "x2": round(xyxy[2], 1),
                            "y2": round(xyxy[3], 1)
                        }
                    })

                    if cls_name in statistics:
                        statistics[cls_name] += 1

        total = sum(statistics.values())

        return {
            "detections": detections,
            "total_count": total,
            "statistics": statistics
        }

    def save_annotated_image(self, image_path: str, output_dir: str, conf: float = 0.25) -> str:
        device = "0" if settings.YOLO_MODEL_TYPE == "pt" else "cpu"
        results = self._model.predict(
            source=image_path,
            conf=conf,
            device=device,
            save=True,
            project=output_dir,
            name="annotated",
            verbose=False
        )
        annotated_path = os.path.join(output_dir, "annotated", os.path.basename(image_path))
        return annotated_path

    def detect_video(self, video_path: str, task_id: int, db_session, conf: float = 0.25) -> dict:
        from app.models.detection import VideoTask

        device = "0" if settings.YOLO_MODEL_TYPE == "pt" else "cpu"

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        result_dir = os.path.join(settings.UPLOAD_DIR, "video_results")
        os.makedirs(result_dir, exist_ok=True)
        result_filename = f"result_{task_id}_{uuid.uuid4().hex[:8]}.mp4"
        result_path = os.path.join(result_dir, result_filename)

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(result_path, fourcc, fps, (width, height))

        statistics = {cls: 0 for cls in VEHICLE_CLASSES}
        processed_frames = 0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                results = self._model.predict(
                    source=frame,
                    conf=conf,
                    device=device,
                    verbose=False
                )

                annotated_frame = results[0].plot()
                out.write(annotated_frame)

                boxes = results[0].boxes
                if boxes is not None:
                    for i in range(len(boxes)):
                        cls_id = int(boxes.cls[i].item())
                        cls_name = results[0].names.get(cls_id, f"class_{cls_id}")
                        if cls_name in statistics:
                            statistics[cls_name] += 1

                processed_frames += 1
                progress = int((processed_frames / total_frames) * 100) if total_frames > 0 else 0

                if processed_frames % 30 == 0:
                    task = db_session.query(VideoTask).filter(VideoTask.id == task_id).first()
                    if task:
                        task.progress = progress
                        db_session.commit()

        finally:
            cap.release()
            out.release()

        task = db_session.query(VideoTask).filter(VideoTask.id == task_id).first()
        if task:
            task.status = "done"
            task.progress = 100
            task.result_path = result_path
            task.statistics_json = json.dumps(statistics, ensure_ascii=False)
            db_session.commit()

        total = sum(statistics.values())
        return {
            "result_path": result_path,
            "total_count": total,
            "statistics": statistics,
            "total_frames": processed_frames
        }
