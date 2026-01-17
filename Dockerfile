# Dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/ .
# Models should be generated before build or generated during build?
# To save time, we assume models are generated and copied. 
# Alternatively, we could run train.py here, but that requires the data.
# The user's Dockerfile just copies backend/ . 
# We should assume 'models/' exists in backend/ when this is built.
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
