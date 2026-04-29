FROM python:3.11-slim

LABEL maintainer="Paul Sentongo <nankyamaggie8@gmail.com>"
LABEL description="AURORA Breast Cancer Subtype Switching Prediction — CPU-only"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

# Generate synthetic data and train models at build time
# (Remove this line and mount real data via volume for production)
RUN python scripts/train.py --trials 20 --no-fusion 2>/dev/null || echo "Training skipped — run manually"

EXPOSE 8000 8501

CMD ["bash", "-c", "uvicorn api.main:app --host 0.0.0.0 --port 8000 & streamlit run app/streamlit_app.py --server.port 8501 --server.address 0.0.0.0"]
