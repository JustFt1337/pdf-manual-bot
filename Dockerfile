FROM python:3.14-slim
WORKDIR /opt/pdf-manual-bot
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MANUALBOT_AUTO=1 \
    MANUALBOT_LEGACY_APP_DIR=/app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home translator \
    && mkdir -p /app/local /opt/pdf-manual-bot/local \
    && chown translator /app/local /opt/pdf-manual-bot/local
COPY manualbot/ manualbot/
COPY assets/ assets/
COPY main.py .
USER translator
RUN python /opt/pdf-manual-bot/main.py --check-runtime
ENTRYPOINT ["python", "/opt/pdf-manual-bot/main.py"]
