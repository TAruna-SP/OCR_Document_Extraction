## Intelligent Document Extraction Pipeline

An AI-powered document processing pipeline built using Python, Streamlit, OCR, OpenCV, and Groq LLM.

The application can classify various identity documents, extract important fields, assign confidence scores, and flag low-confidence fields for human review.

#### Features
- OCR-based text extraction
- Document classification
- Intelligent field extraction
- Structured JSON output
- Confidence scoring per field
- Human review flagging
- Handwritten text handling support
- Streamlit-based UI

#### Supported Document Types
- Aadhaar Card
- PAN Card
- Driving Licence
- Passport
- NACH / ECS Mandate
- FATCA Annexure Form
- Benefit Illustration Declaration
- Moral Hazard Questionnaire
- Multiple Policies Consent Form
- Suitability Profiler Declaration

#### Tech Stack
- Python
- Streamlit
- Tesseract OCR
- OpenCV
- LangChain
- Groq LLM
- Pillow
- NumPy

#### Project Architecture
```
Document Image
       ↓
Image Preprocessing
       ↓
OCR Extraction
       ↓
Document Classification
       ↓
Field Extraction
       ↓
Confidence Scoring
       ↓
Human Review Flagging
```
#### Project Architecture
```
document_extraction_pipeline/
│
├── app.py
├── .env
├── requirements.txt
├── README.md
├── documents/
├── screenshots/
```
