FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
# CPU-only PyTorch wheels keep the image small; use a CUDA base image for GPU serving
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY autolabel ./autolabel
COPY api ./api

EXPOSE 8000
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
