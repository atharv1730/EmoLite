FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir "transformers>=4.40,<5" "fastapi>=0.110,<1" "uvicorn>=0.27,<1" "pydantic>=2.0,<3"

COPY config.py .
COPY api/ api/
COPY model/__init__.py model/
COPY model/quantize.py model/
COPY artifacts/model_quantized/ artifacts/model_quantized/

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
