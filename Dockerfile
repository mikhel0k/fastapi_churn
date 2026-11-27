FROM python:3.14-slim
LABEL authors="lev"

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["python", "-m", "pytest", "-q"]

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
