import os
import tempfile
import logging
from openai import OpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser
from langchain.schema.runnable import RunnableMap
from fastapi import UploadFile, HTTPException

from app.config.settings import config
from app.models.pydantic_schemas import GuideOutline

logger = logging.getLogger(__name__)

class AudioProcessingService:
    def __init__(self):
        self.openai_client = None
        self.audio_chain = None
        self.audio_parser = None
        self._setup_audio_processing()
    
    def _setup_audio_processing(self):
        """Setup audio processing matching Flask"""
        try:
            # Get API keys
            google_api_key = os.environ.get("GOOGLE_API_KEY")
            openai_api_key = os.environ.get("OPENAI_API_KEY_1")
            
            if not google_api_key or not openai_api_key:
                logger.warning("Audio processing API keys not found")
                return
            
            # Initialize OpenAI client
            self.openai_client = OpenAI(api_key=openai_api_key)
            
            # Initialize language model
            llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
            self.audio_parser = PydanticOutputParser(pydantic_object=GuideOutline)
            
            # Create prompt template matching Flask
            prompt = PromptTemplate.from_template("""
## Medical Data Extraction and Correction Prompt

The medical text provided below may contain transcription errors, speech recognition mistakes, or inconsistencies. 
Make sure all the fields are correct and instead of brand names, use the generic medicine name.
Correct such issues, terminology or context.

You are a certified medical coding specialist and clinical documentation expert with advanced error correction capabilities. 
Extract structured clinical data from the following text with precision.

**MEDICAL TEXT:**
"{input}"

**INSTRUCTIONS:**

### 1. Medical Term Auto-Correction
- **Automatically identify and correct** misspelled, mispronounced, or incorrectly transcribed medical terms
- **Apply phonetic matching** for speech recognition errors
- **Use medical context clues** to determine the intended term
- **Standardize abbreviations** to full medical terms

### 2. Medication Processing
- Include dosage, route and indication
- **Convert brand names to generic names**
- **Correct dosage formats**

### 3. Clinical Term Standardization
- **Anatomical terms:** Use proper medical terminology
- **Condition names:** Apply ICD-10 standard terminology
- **Procedure names:** Use CPT standard descriptions

{format_instructions}

Return data in the specified structured format only, with all medical terminology properly corrected and standardized.
""")
            
            # Create processing chain
            self.audio_chain = (
                RunnableMap({
                    "input": lambda x: x["sentence"],
                    "format_instructions": lambda _: self.audio_parser.get_format_instructions()
                })
                | prompt
                | llm
                | self.audio_parser
            )
            
            logger.info("✅ Audio processing components initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize audio processing: {e}")
    
    async def transcribe_audio_file(self, audio_file: UploadFile) -> str:
        """Transcribe audio/video using OpenAI Whisper API"""
        if not self.openai_client:
            raise HTTPException(
                status_code=503,
                detail="Audio processing service unavailable"
            )
        
        # Get file extension
        from app.utils.file_utils import get_file_extension
        file_extension = get_file_extension(audio_file.filename)
        
        # Create temporary file
        temp_fd, temp_filename = tempfile.mkstemp(suffix=file_extension)
        
        try:
            # Close file descriptor
            os.close(temp_fd)
            
            # Save uploaded file
            content = await audio_file.read()
            with open(temp_filename, 'wb') as f:
                f.write(content)
            
            logger.info(f"Transcribing {file_extension.upper()} file: {temp_filename}")
            
            # Transcribe
            with open(temp_filename, "rb") as audio_file_obj:
                transcript = self.openai_client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file_obj
                )
            
            transcript_text = transcript.text.strip()
            logger.info(f"Transcription completed: {len(transcript_text)} characters")
            
            return transcript_text
            
        finally:
            # Cleanup temp file
            try:
                if os.path.exists(temp_filename):
                    os.unlink(temp_filename)
            except Exception as e:
                logger.warning(f"Could not delete temp file: {e}")
    
    def extract_medical_data_from_text(self, clinical_text: str) -> dict:
        """Extract structured medical data from text"""
        if not self.audio_chain:
            raise HTTPException(
                status_code=503,
                detail="Medical data extraction not available"
            )
        
        if not clinical_text.strip():
            raise ValueError("Empty text provided")
        
        output = self.audio_chain.invoke({"sentence": clinical_text})
        return output.model_dump()

# Initialize audio service
audio_service = AudioProcessingService()