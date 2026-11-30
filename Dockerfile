FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# Dependencies first, so code changes don't reinstall them.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Editable install keeps PROJECT_ROOT (used for data/ and eval/) at /app.
COPY pyproject.toml ./
COPY src ./src
COPY ui ./ui
RUN pip install -e . --no-deps

EXPOSE 8000 8501
CMD ["uvicorn", "selfrag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
