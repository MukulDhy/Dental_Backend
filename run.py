import uvicorn
import os
from dotenv import load_dotenv

load_dotenv(dotenv_path="./.env")

if __name__ == "__main__":
    print("🚀 Starting Production Dental Analysis API...")
    print(f"📍 Environment check:")
    
    print(f"   - Google API Key: {'✅ Set' if os.getenv('GEMINI_API_KEY') else '❌ Missing'}")
    print(f"   - OpenAI API Key: {'✅ Set' if os.getenv('OPENAI_API_KEY_1') else '❌ Missing'}")
    print("🌐 Starting FastAPI server on 0.0.0.0:8000")
    
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )