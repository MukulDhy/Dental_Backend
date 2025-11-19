import torch
from fastapi.responses import JSONResponse, HTMLResponse

from app.utils.memory_utils import get_system_info
from app.services.model_service import model_manager

async def index():
    """Root endpoint matching Flask"""
    return {"message": "Dental Analysis API is running"}

async def gpu_status():
    """Endpoint to check GPU status and memory availability."""
    if not torch.cuda.is_available():
        return JSONResponse(content={
            "status": "error",
            "gpu_available": False,
            "message": "CUDA is not available. System is using CPU for processing."
        })
    
    try:
        # Get GPU information
        device_name = torch.cuda.get_device_name(0)
        device_count = torch.cuda.device_count()
        cuda_version = torch.version.cuda
        
        # Get memory information
        total_memory = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
        allocated_memory = torch.cuda.memory_allocated() / (1024 * 1024)
        reserved_memory = torch.cuda.memory_reserved() / (1024 * 1024)
        free_memory = total_memory - allocated_memory
        
        # Get compute capability
        compute_capability = torch.cuda.get_device_capability(0)
        cc_version = f"{compute_capability[0]}.{compute_capability[1]}"
        
        # Return comprehensive GPU status matching Flask format
        return JSONResponse(content={
            "status": "success",
            "gpu_available": True,
            "device_name": device_name,
            "device_count": device_count,
            "cuda_version": cuda_version,
            "compute_capability": cc_version,
            "memory": {
                "total_mb": round(total_memory, 2),
                "allocated_mb": round(allocated_memory, 2),
                "reserved_mb": round(reserved_memory, 2),
                "free_mb": round(free_memory, 2),
                "usage_percent": round((allocated_memory / total_memory) * 100, 2)
            },
            "meets_requirements": free_memory > 2000,
            "requirements_message": f"GPU ready with {free_memory:.1f}MB free memory",
            "loaded_models": list(model_manager.models.keys())
        })
    except Exception as e:
        logger.error(f"Error checking GPU status: {e}")
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "gpu_available": True,
                "message": f"Error retrieving GPU information: {str(e)}"
            }
        )

async def test_page():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Dental Analysis Test</title>
        <style>
            body { font-family: Arial, sans-serif; padding: 20px; }
            input[type="file"] { margin: 10px 0; }
            button { padding: 8px 16px; background: #4CAF50; color: white; border: none; cursor: pointer; }
            pre { background: #f4f4f4; padding: 10px; white-space: pre-wrap; word-wrap: break-word; }
        </style>
    </head>
    <body>
        <h2>Upload Dental Image</h2>
        <input type="file" id="fileInput" />
        <button onclick="uploadFile()">Upload</button>
        <h3>Response:</h3>
        <pre id="response"></pre>

        <script>
            async function uploadFile() {
                const file = document.getElementById("fileInput").files[0];
                if (!file) {
                    alert("Please select a file first.");
                    return;
                }
                const formData = new FormData();
                formData.append("file", file);

                const res = await fetch("/api/v1/upload", {
                    method: "POST",
                    body: formData
                });

                const text = await res.text();
                document.getElementById("response").textContent = text;
            }
        </script>
    </body>
    </html>
    """