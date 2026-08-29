# Image captioning - serves the Gradio UI by default.
# To serve the FastAPI API instead, override CMD at `docker run` time (see README).

FROM python:3.11-slim

WORKDIR /app

# libgl1 is required by some Pillow/torchvision image codecs at runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY image_captioning/ ./image_captioning/
COPY app.py api.py ./

# The trained checkpoint is NOT baked into the image - mount it at runtime
# instead (see README "Docker" section), so checkpoints can be swapped
# without rebuilding the image.

EXPOSE 7860 8000

CMD ["python", "app.py"]
