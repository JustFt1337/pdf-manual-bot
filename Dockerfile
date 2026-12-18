FROM python:3.14-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MANUALBOT_AUTO=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home translator && mkdir /app/local && chown translator /app/local
COPY manualbot/ manualbot/
COPY assets/ assets/
COPY main.py .
USER translator
CMD ["python", "main.py"]
