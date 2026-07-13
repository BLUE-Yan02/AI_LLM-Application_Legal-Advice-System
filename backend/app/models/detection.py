from sqlalchemy import Column, Integer, String, Text, ForeignKey, DateTime
from datetime import datetime
from app.core.database import Base


class DetectionRecord(Base):
    __tablename__ = "detection_records"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    file_type = Column(String(10))
    original_filename = Column(String(255))
    file_path = Column(String(500))
    result_image_path = Column(String(500), nullable=True)
    detections_json = Column(Text)
    statistics_json = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)


class VideoTask(Base):
    __tablename__ = "video_tasks"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    original_filename = Column(String(255))
    file_path = Column(String(500))
    status = Column(String(20), default="pending")
    result_path = Column(String(500), nullable=True)
    statistics_json = Column(Text, nullable=True)
    progress = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
