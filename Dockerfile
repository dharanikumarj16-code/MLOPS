# Base image: lightweight Linux with Python 3.13 (matches local .venv)
FROM python:3.13-slim

# Set the working directory inside the container (creates it if missing)
WORKDIR /app

# Copy only requirements.txt first so Docker can cache the pip install layer
# when only app.py or model.pkl changes
COPY requirements.txt .

# Install Python dependencies without saving pip's cache (keeps image smaller)
RUN pip install --no-cache-dir -r requirements.txt

# Copy the FastAPI app, trained model, and metadata into /app
COPY app.py model.pkl model_meta.json ./

# Document that the container listens on port 8000 (you still pass -p when running)
EXPOSE 8000

# Default command to start the FastAPI server, listening on all interfaces
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
