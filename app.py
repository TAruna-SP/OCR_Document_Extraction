import os
import json
import streamlit as st
import pytesseract
import cv2
import numpy as np

from PIL import Image
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# TESSERACT PATH

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# LOAD ENV VARIABLES

load_dotenv()

# LOAD GROQ MODEL

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# STREAMLIT PAGE CONFIG

st.set_page_config(page_title="Document Extraction Pipeline", page_icon="📄")

st.title("📄 Intelligent Document Extraction Pipeline")

st.write("""
    Upload a document image for:
    - OCR text extraction
    - document classification
    - intelligent field extraction
    - confidence scoring
    - human review flagging
    """)

# FILE UPLOADER

uploaded_file = st.file_uploader("Upload Document", type=["png", "jpg", "jpeg"])

# MAIN PIPELINE

if uploaded_file:

    # LOAD IMAGE

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Document", use_container_width=True)

    # IMAGE PREPROCESSING

    image_np = np.array(image)

    gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)

    threshold = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)[1]

    # OCR EXTRACTION

    with st.spinner("Performing OCR extraction..."):

        extracted_text = pytesseract.image_to_string(threshold)

    st.subheader("Extracted OCR Text")

    st.text_area("OCR Output", extracted_text, height=300)

    # DOCUMENT CLASSIFICATION

    classification_prompt = f"""
    You are a document classification expert.

    Classify this document into ONE of these categories:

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

    Reply ONLY with document type.

    Document Text:
    {extracted_text}
    """

    document_type = llm.invoke(classification_prompt).content.strip()

    st.subheader("Document Type")

    st.success(document_type)

    # FIELD EXTRACTION

    extraction_prompt = f"""
    You are an intelligent document extraction system.

    Extract important fields from this document.

    Document Type:
    {document_type}

    Handwritten fields may contain OCR errors.
    Use best judgement while extracting values.

    IMPORTANT RULES:
    - Return ONLY valid JSON
    - Do NOT include explanations
    - Do NOT include markdown
    - Do NOT write ```json
    - Confidence must be between 0 and 1

    Required JSON format:

    {{
      "field_name": {{
        "value": "extracted value",
        "confidence": 0.95
      }}
    }}

    Document Text:
    {extracted_text}
    """

    extraction_response = llm.invoke(extraction_prompt)

    structured_output = extraction_response.content

    # CLEAN OUTPUT

    structured_output = structured_output.replace("```json", "")

    structured_output = structured_output.replace("```", "")

    structured_output = structured_output.strip()

    # SHOW RAW OUTPUT

    st.subheader("Raw LLM Output")

    st.write(structured_output)

    # JSON PARSING

    try:

        extracted_json = json.loads(structured_output)

        st.subheader("Structured JSON Output")

        st.json(extracted_json)

    except Exception as e:

        st.error(f"JSON parsing failed: {e}")

        extracted_json = {}

    # CONFIDENCE THRESHOLD

    CONFIDENCE_THRESHOLD = 0.80

    # REVIEW FLAGS

    review_flags = []

    for field, details in extracted_json.items():

        confidence = details.get("confidence", 0)

        value = details.get("value", "")

        if confidence < CONFIDENCE_THRESHOLD:

            review_flags.append(
                {
                    "field": field,
                    "value": value,
                    "confidence": confidence,
                    "status": "Needs Human Review",
                }
            )

    # DISPLAY REVIEW REPORT

    st.subheader("Review Flags")

    if review_flags:

        st.warning("Some fields require human review.")

        st.json(review_flags)

    else:

        st.success("No low-confidence fields detected.")

    # OCR FAILURE CASES

    st.subheader("Observed OCR Challenges")

    st.markdown("""
    - Handwritten text may produce OCR inaccuracies
    - Low-quality scans reduce extraction accuracy
    - Small fonts and blurred images affect confidence
    - Complex document layouts may confuse OCR
    """)

    # CONFIDENCE THRESHOLD RATIONALE

    st.subheader("Confidence Threshold Rationale")

    st.write(f"""
        Confidence threshold set at {CONFIDENCE_THRESHOLD}.

        Fields below this threshold are flagged
        for human review because OCR and handwritten
        extraction can be error-prone in insurance workflows.
        """)
