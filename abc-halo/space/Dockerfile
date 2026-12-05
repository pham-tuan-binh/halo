# The Space image (Docker SDK). Built from the folder build.py stages, never from the monorepo.
#   docker build -t abc-space . && docker run --rm -p 7860:7860 abc-space
FROM python:3.12.12-slim-bookworm

# OSMesa renders MuJoCo on the CPU: a CPU Space has no GPU and no EGL driver.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libosmesa6 libgl1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# ABC (our fork) at its pinned commit and its sha256-checked simulator assets, into the image.
COPY vendor/fetch_abc.py /tmp/fetch_abc.py
RUN python /tmp/fetch_abc.py --root /opt/abc && rm /tmp/fetch_abc.py

# Spaces run the container as uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PYTHONPATH=/home/user/app/vendor:/home/user/app \
    PYTHONUNBUFFERED=1 \
    ABC_ROOT=/opt/abc \
    MUJOCO_GL=osmesa \
    PYOPENGL_PLATFORM=osmesa \
    GRADIO_ANALYTICS_ENABLED=False \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HALO_TORCH_NUM_THREADS=1 \
    ABC_SPACE_WORKDIR=/tmp/abc-space
WORKDIR /home/user/app
COPY --chown=user . .
EXPOSE 7860
CMD ["python", "app.py"]
