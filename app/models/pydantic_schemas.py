from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime

class GuideOutline(BaseModel):
    """Medical data schema matching Flask"""
    Symptoms: List[str] = Field(description="List of symptoms of the patient.")
    Examination_Findings: str = Field(description="Findings received by performing tests.")
    Diagnosis: str = Field(description="Diagnosis of the condition.")
    Lab_Investigation: List[str] = Field(description="Details about lab investigations performed.")
    Lab_Results: List[str] = Field(description="Results obtained from laboratory tests.")
    Procedures: List[str] = Field(description="List of general medical procedures performed.")
    Medication: Dict[str, str] = Field(
        description="List of medications prescribed with their Dosage. Add route and indication in (). With ATC code for medicine mentioned."
    )
    Dental_Procedures: List[str] = Field(description="List of dental procedures performed.")

class ProcessingResponse(BaseModel):
    status: str
    message: Optional[str] = None
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

class SystemStatus(BaseModel):
    status: str
    gpu_available: bool
    message: Optional[str] = None
    memory: Optional[Dict[str, float]] = None

class UploadResponse(BaseModel):
    request_id: str
    status: str
    message: str