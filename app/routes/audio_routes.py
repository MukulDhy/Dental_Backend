from fastapi import APIRouter, UploadFile, File
from app.controllers import audio_controller

router = APIRouter()

# Audio processing routes
router.add_api_route("/process_medical_audio", audio_controller.process_medical_audio, methods=["POST"])
router.add_api_route("/health", audio_controller.health_check, methods=["GET"])