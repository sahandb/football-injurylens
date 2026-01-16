FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY train.py .
COPY predict.py .
COPY serve.py .
COPY model.bin .

# Expose port
EXPOSE 9696

# Run the prediction service
# Can use either predict.py or serve.py
CMD ["python", "serve.py"]
