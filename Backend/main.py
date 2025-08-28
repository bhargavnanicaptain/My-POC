from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import PyPDF2
import io
import google.generativeai as genai
import os
from typing import List
from dotenv import load_dotenv
 
load_dotenv()
 
app = FastAPI()
 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
 
documents = []
gemini_model = None
 
class QueryRequest(BaseModel):
    query: str
 
class ChatResponse(BaseModel):
    response: str
    sources: List[str]
 
def get_gemini_model():
    global gemini_model
    if gemini_model is None:
        api_key = os.getenv("GEMINI_API_KEY")
        genai.configure(api_key=api_key)
        gemini_model = genai.GenerativeModel('gemini-1.5-flash')
    return gemini_model
 
@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        print(f"Received file: {file.filename}")
       
        if not file.filename or not file.filename.endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Only PDF files supported")
       
        content = await file.read()
        print(f"File size: {len(content)} bytes")
       
        if len(content) == 0:
            raise HTTPException(status_code=400, detail="Empty file")
       
        # Extract text
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
       
        print(f"Extracted text length: {len(text)}")
       
        if len(text.strip()) < 5:
            raise HTTPException(status_code=400, detail="No text found in PDF")
       
        # Store entire document
        documents.append({
            'text': text,
            'filename': file.filename
        })
       
        print("Upload successful")
        return {"message": f"Document {file.filename} uploaded successfully"}
       
    except HTTPException:
        raise
    except Exception as e:
        print(f"Upload error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")
 
@app.post("/search", response_model=ChatResponse)
async def search_and_chat(request: QueryRequest):
    if not documents:
        return ChatResponse(response="No documents found. Please upload a PDF first.", sources=[])
   
    # Use all document text as context
    context = "\n".join([doc['text'] for doc in documents])
    sources = [doc['filename'] for doc in documents]
   
    prompt = f"""Based on the following context, answer the user's question:
 
Context:
{context}
 
Question: {request.query}
 
Answer:"""
   
    try:
        model = get_gemini_model()
        response = model.generate_content(prompt)
        answer = response.text
    except Exception as e:
        answer = f"Error: {str(e)}"
   
    return ChatResponse(response=answer, sources=sources)
 
@app.get("/")
async def root():
    return {"message": "API running"}
 
@app.get("/test")
async def test():
    return {"status": "working", "documents": len(documents)}
 
@app.get("/debug")
async def debug():
    if documents:
        return {"text_preview": documents[0]['text'][:500]}
    return {"message": "No documents uploaded"}
 