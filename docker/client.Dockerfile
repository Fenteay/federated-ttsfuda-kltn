FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY fedttsfuda ./fedttsfuda
COPY run_client_v1.py ./

RUN python -m pip install --upgrade "pip<25" "setuptools<81" wheel \
    && python -m pip install -e . \
    && python -m pip install --no-deps \
       torchvision==0.15.2 \
       --index-url https://download.pytorch.org/whl/cu117 \
    && python -m pip install "numpy<2" \
    && python -c "import torch, torchvision, numpy; \
print('torch=', torch.__version__); \
print('torchvision=', torchvision.__version__); \
print('cuda=', torch.version.cuda); \
print('numpy=', numpy.__version__)"

WORKDIR /workspace

ENTRYPOINT ["python", "/app/run_client_v1.py"]
