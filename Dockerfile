FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt requirements-transformer.txt ./
RUN pip install --no-cache-dir -r requirements.txt
# Build with --build-arg WITH_TRANSFORMERS=1 to serve a fine-tuned transformer instead of TF-IDF.
ARG WITH_TRANSFORMERS=0
RUN if [ "$WITH_TRANSFORMERS" = "1" ]; then \
      pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
      pip install --no-cache-dir -r requirements-transformer.txt; \
    fi
COPY src/ src/
COPY data/ data/
COPY results/tfidf_search.json results/tfidf_search.json
# The default model is trained at build time from the committed splits, so the image works as-is.
RUN python src/train_baseline.py
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
