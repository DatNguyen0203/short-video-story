FROM python:3.11-slim

WORKDIR /app

COPY telegram_bot/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY telegram_bot/app.py /app/app.py

CMD ["python", "/app/app.py"]
