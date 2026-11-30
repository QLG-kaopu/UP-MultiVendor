"""Compatibility entry point for the original YOLO26s detection release."""

if __package__:
    from .predict_yolo26 import Predictor, main
else:
    from predict_yolo26 import Predictor, main


def predict(package, image, device="cpu", confidence=0.25):
    return Predictor(package, device).predict(image, confidence=confidence)


if __name__ == "__main__":
    main(detector_only=True)
