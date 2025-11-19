import logging
from fastapi import UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

from app.services.audio_service import audio_service
from app.utils.file_utils import validate_file_upload, get_file_extension

logger = logging.getLogger(__name__)

async def process_medical_audio(audio: UploadFile = File(...)):
    """
    Process medical audio files - matching Flask endpoint exactly.
    Returns only the medical data JSON.
    """
    try:
        # Validate file
        if audio.filename == '':
            return JSONResponse(
                status_code=400,
                content={'error': 'No audio/video file selected'}
            )
        
        # Validate format
        file_extension = get_file_extension(audio.filename)
        supported_formats = ['.mp3', '.mp4', '.wav', '.m4a', '.flac', '.ogg']
        
        if file_extension not in supported_formats:
            return JSONResponse(
                status_code=400,
                content={
                    'error': f'Unsupported file format: {file_extension}',
                    'supported_formats': ['MP3', 'MP4', 'WAV', 'M4A', 'FLAC', 'OGG'],
                    'uploaded_file': audio.filename
                }
            )
        
        logger.info(f"🎵 Processing medical {file_extension.upper()} file: {audio.filename}")
        
        # Step 1: Transcribe
        try:
            transcript_text = await audio_service.transcribe_audio_file(audio)
            logger.info(f"✅ Transcription successful: {len(transcript_text)} characters")
        except Exception as e:
            logger.error(f"❌ Transcription failed: {str(e)}")
            return JSONResponse(
                status_code=500,
                content={
                    'error': f'Audio/video transcription failed: {str(e)}',
                    'step': 'transcription',
                    'file_format': file_extension.upper(),
                    'uploaded_file': audio.filename
                }
            )
        
        # Step 2: Extract medical data
        try:
            medical_data = audio_service.extract_medical_data_from_text(transcript_text)
            logger.info("✅ Medical data extraction successful")
        except Exception as e:
            logger.error(f"❌ Medical data extraction failed: {str(e)}")
            return JSONResponse(
                status_code=500,
                content={
                    'error': f'Medical data extraction failed: {str(e)}',
                    'step': 'extraction',
                    'transcript': transcript_text,
                    'file_format': file_extension.upper(),
                    'uploaded_file': audio.filename
                }
            )
        
        # Return only medical data - matching Flask
        return JSONResponse(content=medical_data)
        
    except Exception as e:
        logger.error(f"💥 Unexpected error: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={
                'error': f'Unexpected error: {str(e)}',
                'step': 'general'
            }
        )

async def health_check():
    """Health check endpoint matching Flask"""
    return JSONResponse(content={
        'status': 'healthy',
        'message': 'Medical audio processing API is running',
        'environment_loaded': bool(os.environ.get('GOOGLE_API_KEY') and os.environ.get('OPENAI_API_KEY_1'))
    })