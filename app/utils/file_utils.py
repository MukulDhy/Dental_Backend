import os
import tempfile
from pathlib import Path
from typing import Optional
# from werkzeug.utils import secure_filename
from fastapi import UploadFile, HTTPException

from app.config.settings import config

def allowed_file(filename: str) -> bool:
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in config.ALLOWED_EXTENSIONS

def validate_file_upload(file: UploadFile) -> None:
    """Validate uploaded file matching Flask behavior"""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected")
    
    if not allowed_file(file.filename):
        raise HTTPException(status_code=400, detail="Invalid file format")

async def save_upload_file(upload_file: UploadFile) -> str:
    """Save uploaded file to disk"""
    # filename = secure_filename(upload_file.filename)
    filename = (upload_file.filename)
    file_path = Path(config.UPLOAD_FOLDER) / filename
    
    content = await upload_file.read()
    with open(file_path, 'wb') as f:
        f.write(content)
    
    await upload_file.seek(0)
    return str(file_path)

def get_file_extension(filename: str) -> str:
    """Get file extension matching Flask implementation"""
    if not filename:
        return '.mp3'
    
    filename_lower = filename.lower()
    supported_audio_formats = {'.mp4', '.mp3', '.wav', '.m4a', '.flac', '.ogg'}
    
    for ext in supported_audio_formats:
        if filename_lower.endswith(ext):
            return ext
    
    return '.mp3'