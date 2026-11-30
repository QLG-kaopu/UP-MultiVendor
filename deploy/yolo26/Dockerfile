# Supply a trusted vendor image containing a matched Python, Torch and TorchVision.
ARG TORCH_IMAGE
FROM ${TORCH_IMAGE}
WORKDIR /opt/up-predict
COPY deploy/yolo26/requirements.txt .
RUN python -m pip install --no-deps --no-cache-dir -r requirements.txt && \
    python -c "import cv2, numpy, torch, torchvision; from PIL import Image"
COPY tools/predict_image.py .
ENTRYPOINT ["python", "/opt/up-predict/predict_image.py"]
