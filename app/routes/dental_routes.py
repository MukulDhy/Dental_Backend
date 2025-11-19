from fastapi import APIRouter, UploadFile, File
from app.controllers import dental_controller

router = APIRouter()

# Dental image processing routes
router.add_api_route("/upload", dental_controller.upload_dental_image, methods=["POST"])
router.add_api_route("/upload1", dental_controller.upload_rvg_image, methods=["POST"])
router.add_api_route("/numbering-mapping", dental_controller.process_numbering_mapping, methods=["POST"])
router.add_api_route("/status/{filename}", dental_controller.check_status, methods=["GET"])