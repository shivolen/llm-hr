from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from pipeline import process_raw_text
import uvicorn

app = FastAPI(title="HR Multilingual IE MVP")

@app.post("/process")
async def process(file: UploadFile = File(...)):
    content = await file.read()
    try:
        text = content.decode('utf-8')
    except:
        text = content.decode('latin-1', errors='ignore')
    result = process_raw_text(text, filename=file.filename)
    return JSONResponse(result)

@app.get("/health")
async def health():
    return {"status":"ok"}

if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8000)
