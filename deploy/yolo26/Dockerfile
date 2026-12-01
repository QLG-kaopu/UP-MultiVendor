# Supply a trusted vendor image containing a matched Python, Torch and TorchVision.
ARG TORCH_IMAGE
FROM ${TORCH_IMAGE} AS dependencies
USER 0
WORKDIR /tmp/up-build
COPY deploy/yolo26/requirements.txt .
RUN python -m pip install --target /opt/up-predict --no-deps --no-cache-dir -r requirements.txt

# Inherit the vendor's runtime user and leave its Torch installation untouched.
FROM ${TORCH_IMAGE}
WORKDIR /opt/up-predict
COPY --from=dependencies /opt/up-predict/ ./
COPY tools/predict_image.py .
RUN python -c "import cv2, numpy, torch, torchvision; from PIL import Image"
ENTRYPOINT ["python", "/opt/up-predict/predict_image.py"]
