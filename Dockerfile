FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .

# Instalamos PyTorch en versión CPU para que sea ligero en Render
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY . .

EXPOSE 5000

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "app:app"]