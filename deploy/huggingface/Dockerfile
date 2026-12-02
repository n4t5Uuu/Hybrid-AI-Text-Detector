# Detector API for a Hugging Face Docker Space (CPU). Build context = the Space repo:
# this folder's files plus src/ and data/processed/models/xgb_hybrid.json.
FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt \
    && python -m spacy download en_core_web_sm

# Spaces run the container as uid 1000.
RUN useradd -m -u 1000 user
USER user

# Bake ELECTRA into the image so startup does not depend on the Hub.
RUN python -c "from transformers import AutoModel, AutoTokenizer; n = 'google/electra-base-discriminator'; AutoTokenizer.from_pretrained(n); AutoModel.from_pretrained(n)"

COPY --chown=user src ./src
COPY --chown=user data ./data

EXPOSE 7860
CMD ["uvicorn", "api.main:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "7860"]
