FROM python:3.11-slim

WORKDIR /app

# Copiar SOLO las dependencias primero (aprovecha la caché de capas)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar la API y el modelo entrenado
COPY api/ ./api/
COPY models/ ./models/

# Render inyecta PORT (10000 por defecto); en local se puede cambiar con -e PORT=...
ENV PORT=10000
EXPOSE 10000

# Escuchar en 0.0.0.0 y en el puerto definido por PORT
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
