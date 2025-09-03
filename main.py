from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from PIL import Image
import pytesseract
import io
import re
import json
import os
import requests
import os
import json
from dotenv import load_dotenv

load_dotenv()
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY", "")
pytesseract.pytesseract.tesseract_cmd = r"C:/Program Files/Tesseract-OCR/tesseract.exe"

os.environ["TESSDATA_PREFIX"] = r"C:/Program Files/Tesseract-OCR/tessdata/"
POPPLER_PATH = r"C:/Program Files/poppler-24.08.0/Library/bin"

# Data model
class BillData(BaseModel):
    account_number: str = None
    customer_name: str = None
    total_amount: str = None
    bill_type: str = None

# FastAPI app
app = FastAPI()

def extract_text_from_image(image: Image.Image) -> str:
    """Extract text using OCR"""
    try:
        text = pytesseract.image_to_string(image)
        return text.strip()
    except Exception as e:
        raise Exception(f"OCR failed: {str(e)}")

def extract_data_with_patterns(text: str) -> dict:
    """Extract specific data using regex patterns"""
    data = {
        "account_number": None,
        "customer_name": None, 
        "total_amount": None,
        "bill_type": None
    }
    
    # Account number patterns
    account_patterns = [
        r'electricity\s*a/c\s*no[\s:]*(\d+)',
        r'account\s*no[\s:]*(\d+)',
        r'a/c\s*no[\s:]*(\d+)'
    ]
    
    for pattern in account_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            data["account_number"] = match.group(1)
            break
    
    # Customer name patterns
    name_patterns = [
        r'(?:rev|mr|mrs|ms)\.?\s*([A-Z][A-Z\s]+?)(?:\n|GEDARA)',
        r'name[\s:]*([A-Z][A-Z\s]+?)(?:\n|$)'
    ]
    
    for pattern in name_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            data["customer_name"] = match.group(1).strip()
            break
    
    # Total amount patterns
    amount_patterns = [
        r'total\s*amount\s*due[\s:]*(?:rs\.?|₹)?\s*([\d,]+\.?\d*)',
        r'total\s*due[\s:]*(?:rs\.?|₹)?\s*([\d,]+\.?\d*)',
        r'amount\s*due[\s:]*(?:rs\.?|₹)?\s*([\d,]+\.?\d*)'
    ]
    
    for pattern in amount_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            data["total_amount"] = match.group(1)
            break
    
    # Bill type detection
    if "electricity" in text.lower():
        data["bill_type"] = "Electricity"
    elif "water" in text.lower():
        data["bill_type"] = "Water"
    elif "gas" in text.lower():
        data["bill_type"] = "Gas"
    else:
        data["bill_type"] = "Unknown"
    
    return data

def extract_with_mistral(text: str) -> dict:
    """Fallback extraction using Together AI Mistral model"""
    if not TOGETHER_API_KEY:
        return {}

    url = "https://api.together.xyz/v1/chat"
    headers = {
        "Authorization": f"Bearer {TOGETHER_API_KEY}",
        "Content-Type": "application/json"
    }

    prompt = f"""
    Extract these fields from the bill text and return as JSON:
    - account_number
    - customer_name  
    - total_amount
    - bill_type

    Text: {text[:1500]}

    Return only JSON:
    """

    payload = {
        "model": "mistralai/Mistral-7B-Instruct-v0.1",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
    }

    try:
        response = requests.post(url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
        raw_output = data["choices"][0]["message"]["content"]
        return json.loads(raw_output)
    except Exception as e:
        print(f"LLM extraction failed: {e}")
        return {}


@app.post("/extract")
async def extract_bill_data(file: UploadFile = File(...)):
    """Extract data from bill image"""
    
    try:
        # Read image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Extract text with OCR
        raw_text = extract_text_from_image(image)
        
        if not raw_text:
            raise HTTPException(status_code=400, detail="No text found in image")
        
        # Extract data using patterns
        extracted_data = extract_data_with_patterns(raw_text)
        
        # If pattern extraction failed, try Mistral LLM
        if not any(extracted_data.values()) and TOGETHER_API_KEY:
            mistral_data = extract_with_mistral(raw_text)
            if mistral_data:
                extracted_data.update(mistral_data)
        
        return {
            "success": True,
            "data": extracted_data,
            "raw_text": raw_text
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "data": {}
        }

@app.get("/")
def root():
    return {"message": "Bill Data Extractor API"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)