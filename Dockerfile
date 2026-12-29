FROM python:3.13-slim

WORKDIR /app

# XGBoost needs OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Run train.py first to create model.joblib
COPY features.py predict.py model.joblib ./

USER nobody
EXPOSE 9696
CMD ["uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "9696"]
