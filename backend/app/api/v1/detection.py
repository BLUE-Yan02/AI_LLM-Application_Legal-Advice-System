import os
import uuid
import json
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, BackgroundTasks, Query
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from pydantic import BaseModel

from app.core.database import get_db
from app.core.config import settings
from app.models.user import User
from app.models.detection import DetectionRecord, VideoTask
from app.api.v1.auth import get_current_user
from app.services.detection_service import DetectionService

logger = logging.getLogger(__name__)

router = APIRouter()


class DetectionResponse(BaseModel):
    id: int
    file_type: str
    original_filename: str
    detections: list
    total_count: int
    statistics: dict
    result_image_url: Optional[str] = None
    created_at: str

    class Config:
        from_attributes = True


class VideoTaskResponse(BaseModel):
    id: int
    status: str
    progress: int
    original_filename: str
    result_url: Optional[str] = None
    statistics: Optional[dict] = None
    created_at: str
    updated_at: str

    class Config:
        from_attributes = True


class HistoryResponse(BaseModel):
    id: int
    file_type: str
    original_filename: str
    total_count: int
    statistics: dict
    created_at: str


def _get_detection_service() -> DetectionService:
    return DetectionService()


def _ensure_upload_dirs():
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    os.makedirs(os.path.join(settings.UPLOAD_DIR, "images"), exist_ok=True)
    os.makedirs(os.path.join(settings.UPLOAD_DIR, "videos"), exist_ok=True)
    os.makedirs(os.path.join(settings.UPLOAD_DIR, "results"), exist_ok=True)


@router.post("/image")
async def detect_image(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.01, le=1.0),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    _ensure_upload_dirs()

    ext = os.path.splitext(file.filename)[1] or ".jpg"
    filename = f"{uuid.uuid4().hex}{ext}"
    file_path = os.path.join(settings.UPLOAD_DIR, "images", filename)

    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    try:
        service = _get_detection_service()
        result = service.detect_image(file_path, conf=conf)
        annotated_path = service.save_annotated_image(file_path, os.path.join(settings.UPLOAD_DIR, "results"), conf=conf)
    except Exception as e:
        logger.error(f"Detection failed: {e}")
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")

    record = DetectionRecord(
        user_id=current_user.id,
        file_type="image",
        original_filename=file.filename,
        file_path=file_path,
        result_image_path=annotated_path,
        detections_json=json.dumps(result["detections"], ensure_ascii=False),
        statistics_json=json.dumps(result["statistics"], ensure_ascii=False)
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    result_image_url = f"/api/v1/detection/result-image/{record.id}" if annotated_path else None

    return {
        "id": record.id,
        "file_type": "image",
        "original_filename": file.filename,
        "detections": result["detections"],
        "total_count": result["total_count"],
        "statistics": result["statistics"],
        "result_image_url": result_image_url,
        "created_at": record.created_at.isoformat()
    }


def _run_video_detection(task_id: int, video_path: str, conf: float):
    from app.core.database import SessionLocal
    db = SessionLocal()
    try:
        service = _get_detection_service()
        service.detect_video(video_path, task_id, db, conf=conf)
    except Exception as e:
        logger.error(f"Video detection failed for task {task_id}: {e}")
        task = db.query(VideoTask).filter(VideoTask.id == task_id).first()
        if task:
            task.status = "failed"
            db.commit()
    finally:
        db.close()


@router.post("/video")
async def detect_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.01, le=1.0),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    _ensure_upload_dirs()

    ext = os.path.splitext(file.filename)[1] or ".mp4"
    filename = f"{uuid.uuid4().hex}{ext}"
    file_path = os.path.join(settings.UPLOAD_DIR, "videos", filename)

    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    task = VideoTask(
        user_id=current_user.id,
        original_filename=file.filename,
        file_path=file_path,
        status="pending"
    )
    db.add(task)
    db.commit()
    db.refresh(task)

    background_tasks.add_task(_run_video_detection, task.id, file_path, conf)

    return {
        "task_id": task.id,
        "status": task.status,
        "message": "Video uploaded, processing in background. Poll /video/{task_id} for status."
    }


@router.get("/video/{task_id}")
async def get_video_task_status(
    task_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    task = db.query(VideoTask).filter(
        VideoTask.id == task_id,
        VideoTask.user_id == current_user.id
    ).first()
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    result_url = None
    if task.status == "done" and task.result_path:
        result_url = f"/api/v1/detection/video-download/{task.id}"

    statistics = None
    if task.statistics_json:
        statistics = json.loads(task.statistics_json)

    return {
        "id": task.id,
        "status": task.status,
        "progress": task.progress,
        "original_filename": task.original_filename,
        "result_url": result_url,
        "statistics": statistics,
        "created_at": task.created_at.isoformat(),
        "updated_at": task.updated_at.isoformat()
    }


@router.get("/video-download/{task_id}")
async def download_video_result(
    task_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    task = db.query(VideoTask).filter(
        VideoTask.id == task_id,
        VideoTask.user_id == current_user.id
    ).first()
    if not task or not task.result_path or not os.path.exists(task.result_path):
        raise HTTPException(status_code=404, detail="Result not found")

    return FileResponse(
        task.result_path,
        media_type="video/mp4",
        filename=f"detected_{task.original_filename}"
    )


@router.get("/result-image/{record_id}")
async def get_result_image(
    record_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    record = db.query(DetectionRecord).filter(
        DetectionRecord.id == record_id,
        DetectionRecord.user_id == current_user.id
    ).first()
    if not record or not record.result_image_path or not os.path.exists(record.result_image_path):
        raise HTTPException(status_code=404, detail="Result image not found")

    return FileResponse(
        record.result_image_path,
        media_type="image/jpeg"
    )


@router.get("/history")
async def get_detection_history(
    skip: int = 0,
    limit: int = 20,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    records = db.query(DetectionRecord).filter(
        DetectionRecord.user_id == current_user.id
    ).order_by(DetectionRecord.created_at.desc()).offset(skip).limit(limit).all()

    return [
        {
            "id": r.id,
            "file_type": r.file_type,
            "original_filename": r.original_filename,
            "total_count": len(json.loads(r.detections_json)) if r.detections_json else 0,
            "statistics": json.loads(r.statistics_json) if r.statistics_json else {},
            "created_at": r.created_at.isoformat()
        }
        for r in records
    ]


@router.get("/statistics")
async def get_statistics(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    records = db.query(DetectionRecord).filter(
        DetectionRecord.user_id == current_user.id
    ).all()

    total_stats = {}
    total_detections = 0
    image_count = 0
    video_count = 0

    for r in records:
        if r.file_type == "image":
            image_count += 1
        else:
            video_count += 1

        if r.statistics_json:
            stats = json.loads(r.statistics_json)
            for cls, count in stats.items():
                total_stats[cls] = total_stats.get(cls, 0) + count
                total_detections += count

    return {
        "total_records": len(records),
        "image_count": image_count,
        "video_count": video_count,
        "total_detections": total_detections,
        "class_distribution": total_stats
    }
