import json
import torch
from fastapi import UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from datetime import datetime
from app.services.dental_service import (
    process_dental_image_dual_async, 
    process_rvg_image_dual_async,
    process_numbering_and_mapping_async,
    RequestContext,
    active_requests,
    async_results
)
from app.services.image_service import ImageProcessor
from app.utils.file_utils import validate_file_upload, save_upload_file
from app.utils.memory_utils import check_available_memory

def process_results_to_consolidated_format(results):
    """
    Process individual model results into the consolidated format
    """
    consolidated = {
        "Classification": {},
        "OPG Detection": [],
        "OPG Segmentation": [],
        "Boneloss Key Point": {},
        "processing_info": {}
    }
    
    for result in results:
        model = result.get("model", "")
        data = result.get("data", {})
        
        if model == "age":
            # Use enhanced image results for age
            if "enhanced_image" in data and data["enhanced_image"]:
                consolidated["Classification"]["Age"] = data["enhanced_image"]
        
        elif model == "gender":
            # Use enhanced image results for gender
            if "enhanced_image" in data and data["enhanced_image"]:
                consolidated["Classification"]["Gender"] = data["enhanced_image"]
        
        elif model == "detection":
            # Use enhanced image results for detection
            if "enhanced_image" in data:
                consolidated["OPG Detection"] = data["enhanced_image"]
        
        elif model == "segmentation":
            # Use enhanced image results for segmentation
            if "enhanced_image" in data:
                consolidated["OPG Segmentation"] = data["enhanced_image"]
        
        elif model == "boneloss":
            # Use enhanced image results for boneloss
            if "enhanced_image" in data:
                boneloss_data = data["enhanced_image"]
                consolidated["Boneloss Key Point"] = {
                    "bone_loss_threshold": boneloss_data.get("bone_loss_threshold"),
                    "measurements": boneloss_data.get("measurements", []),
                    "scaling_factor": boneloss_data.get("scaling_factor"),
                    "timestamp": boneloss_data.get("timestamp")
                }
    
    # Add processing info (you might need to adjust these values based on your actual data)
    consolidated["processing_info"] = {
        "dynamic_sizing": True,
        "enhanced": True,
        "file_size_kb": 3106.5,
        "original_image_size": "1440x1151"
    }
    
    return consolidated

async def upload_dental_image(file: UploadFile):
    """
    Endpoint for processing dental images with dual processing (raw + enhanced).
    Returns results as they become available, not all at once.
    """
    # Validate file
    validate_file_upload(file)
    
    # Check memory
    if not check_available_memory():
        return JSONResponse(
            status_code=503,
            content={"error": "Insufficient memory available"}
        )
    
    # Create request context
    context = RequestContext()
    active_requests[context.request_id] = context
    
    try:
        # Save file
        file_path = await save_upload_file(file)
        context.add_temp_file(file_path)
        
        # Process image - get both raw and enhanced paths
        raw_path, enhanced_path = ImageProcessor.preprocess_image(file_path)
        context.add_temp_file(enhanced_path)  # Track enhanced image for cleanup
        overAllResutlt = []
        # Clear GPU memory before processing
        if torch.cuda.is_available():
            torch.cuda.empty_cache()       
        # Create streaming response
        async def generate():
            """Generate results as they become available"""
               
            async for result in process_dental_image_dual_async(raw_path, enhanced_path, context):
                    
                # consolidated_result = 
                overAllResutlt.append(result)
                # yield json.dumps(consolidated_result).encode() + b"\n"
                
                 
                # if result.get("type") == "complete":
                #     # Skip complete results, just end the stream naturally
                #     break
                    
                # elif result.get("type") == "partial":
                #     # Send partial results as they become available
                #     partial_data = {
                #         "status": "processing",
                #         "model": result.get("model"),
                #         "data": result.get("data"),
                #         "timestamp": result.get("timestamp")
                #     }
                #     yield json.dumps(consolidated_result).encode() + b"\n"
                    
                # elif result.get("type") == "error":
                #     # Send error for specific model
                #     error_data = {
                #         "status": "error",
                #         "model": result.get("model"),
                #         "error": result.get("error")
                #     }
                #     yield json.dumps(error_data).encode() + b"\n"
            
            
            consolidated_result = process_results_to_consolidated_format(overAllResutlt)
            yield json.dumps(consolidated_result).encode() + b"\n"
            # Stream ends naturally after all models are processed
        
        # Return streaming response
        return StreamingResponse(
            generate(),
            media_type="application/x-ndjson",
            headers={
                "Cache-Control": "no-cache",
                "X-Request-ID": context.request_id
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")
    finally:
        # Cleanup will happen when context is garbage collected
        if context.request_id in active_requests:
            del active_requests[context.request_id]

async def upload_rvg_image(file: UploadFile):
    """
    Endpoint for processing RVG images with dual processing (raw + enhanced).
    """
    # Validate file
    validate_file_upload(file)
    
    # Create request context
    context = RequestContext()
    active_requests[context.request_id] = context
    
    try:
        # Save file
        file_path = await save_upload_file(file)
        context.add_temp_file(file_path)
        
        # Process image - get both raw and enhanced paths
        raw_path, enhanced_path = ImageProcessor.preprocess_image(file_path)
        context.add_temp_file(enhanced_path)
        
        # Clear GPU memory before processing
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Create streaming response
        async def generate():
            """Generate RVG results as they become available"""
            
            async for result in process_rvg_image_dual_async(raw_path, enhanced_path, context):
                if result.get("type") == "complete":
                    break
                    
                elif result.get("type") == "partial":
                    partial_data = {
                        "status": "processing",
                        "model": result.get("model"),
                        "data": result.get("data"),
                        "timestamp": result.get("timestamp")
                    }
                    yield json.dumps(partial_data).encode() + b"\n"
                    
                elif result.get("type") == "error":
                    error_data = {
                        "status": "error",
                        "model": result.get("model"),
                        "error": result.get("error")
                    }
                    yield json.dumps(error_data).encode() + b"\n"
            
        return StreamingResponse(
            generate(),
            media_type="application/x-ndjson",
            headers={
                "Cache-Control": "no-cache",
                "X-Request-ID": context.request_id
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")
    finally:
        if context.request_id in active_requests:
            del active_requests[context.request_id]

async def process_numbering_mapping(file: UploadFile):
    """
    Endpoint for processing both numbering and mapping with streaming results.
    Returns results as they become available.
    """
    # Validate file
    validate_file_upload(file)
    
    # Create request context
    context = RequestContext()
    active_requests[context.request_id] = context
    
    # Check GPU availability
    use_gpu = torch.cuda.is_available()
    if not use_gpu:
        logger.warning("CUDA not available - processing with CPU (slower performance)")
    else:
        torch.cuda.empty_cache()
    
    try:
        # Save file
        file_path = await save_upload_file(file)
        context.add_temp_file(file_path)
        
        logger.info(f"Processing file: {file.filename}")
        
        # Create streaming response
        async def generate():
            """Generate numbering and mapping results progressively"""
            
            async for result in process_numbering_and_mapping_async(file_path, context):
                if result.get("type") == "complete":
                    break
                    
                elif result.get("type") == "partial":
                    stage = result.get("stage")
                    data = result.get("data")
                    
                    partial_response = {
                        "status": "processing",
                        "stage": stage,
                        "data": data,
                        "timestamp": result.get("timestamp")
                    }
                    yield json.dumps(partial_response).encode() + b"\n"
                    
                elif result.get("type") == "error":
                    error_response = {
                        "status": "error",
                        "error": result.get("error"),
                        "message": result.get("message")
                    }
                    yield json.dumps(error_response).encode() + b"\n"
            
        return StreamingResponse(
            generate(),
            media_type="application/x-ndjson",
            headers={
                "Cache-Control": "no-cache",
                "X-Request-ID": context.request_id
            }
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Failed to process image for numbering and mapping: {str(e)}"
        )
    finally:
        if context.request_id in active_requests:
            del active_requests[context.request_id]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

async def check_status(filename: str):
    """Check processing status for a file"""
    # Check if file is being processed
    for request_id, context in active_requests.items():
        for temp_file in context.temp_files:
            if Path(temp_file).name == filename:
                return JSONResponse(content={
                    "status": "processing",
                    "request_id": request_id,
                    "message": "Request is being processed"
                })
    
    # Check if results exist in async_results
    if filename in async_results:
        return JSONResponse(content={
            "status": "processed",
            "data": async_results[filename]
        })
    
    return JSONResponse(
        status_code=404,
        content={
            "status": "not_found",
            "message": "No such request exists"
        }
    )