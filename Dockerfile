# Container for the Order Intelligence API.  Build:  docker build -t zomato-oi .   Run:  docker run -p 8000:8000 zomato-oi
FROM python:3.13-slim

WORKDIR /app
ENV PYTHONPATH=/app PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# dependencies first so this layer is cached until requirements.txt changes;
# the extra index gives the small CPU build of torch (the default PyPI wheel on Linux pulls in the CUDA libraries)
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# then the code, data files the service reads at run time, and the saved models
COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
