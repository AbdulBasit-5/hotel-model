FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=5000
COPY requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt
# The code lives in /app/backend because app.py and the saved survival model
# import it as the "backend" package (from backend.survival_utils import ...).
COPY . /app/backend
EXPOSE 5000
CMD ["python", "backend/app.py"]
