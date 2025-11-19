from fastapi import APIRouter
from app.controllers import system_controller

router = APIRouter()

# System routes
router.add_api_route("/", system_controller.index, methods=["GET"])
router.add_api_route("/test", system_controller.test_page, methods=["GET"])
router.add_api_route("/gpu-status", system_controller.gpu_status, methods=["GET"])