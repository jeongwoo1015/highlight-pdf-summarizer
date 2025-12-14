FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

# System deps:
# - poppler-utils: pdf2image needs it (pdftoppm/pdfinfo)
# - libgl1/libglib2.0-0: OpenCV/EasyOCR runtime
# - libgomp1: paddle/ocr often needs it
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install deps first (better layer caching)
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy source
COPY . /app

EXPOSE 8501

# Streamlit entry
CMD ["streamlit", "run", "project_summary/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
