from pydantic import BaseModel
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from helper import ragchatbot,vector_store
from fastapi import UploadFile, File
import os
import uvicorn
import webbrowser
import threading
import time

class TextRequest(BaseModel):
    text: str

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)
from fastapi.responses import FileResponse

@app.get("/")
async def home():
    return FileResponse("index.html")

def open_browser():
    webbrowser.open("http://127.0.0.1:8000")

@app.post("/generate")
async def generate_code(text_request: TextRequest):
    code = ragchatbot.generate_response(text_request.text)

    return {"answer": code}

# Upload PDF endpoint
@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):

    # Create uploads folder
    os.makedirs("uploads", exist_ok=True)

    # Save uploaded file
    file_path = f"uploads/{file.filename}"

    with open(file_path, "wb") as f:
        f.write(await file.read())

    # Add PDF to vector database
    vector_store.add_documents(file_path=file_path)

    return {
        "message": f"{file.filename} uploaded successfully"
    }

if __name__ == "__main__":  
    threading.Timer(1, open_browser).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)
    