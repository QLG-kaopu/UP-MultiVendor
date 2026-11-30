"""Compatibility entry point for the YOLO26 release CLI and Python interface."""

if __package__:
    from .predict_image import Predictor, detection_rows, letterbox, main, serve
else:
    from predict_image import Predictor, detection_rows, letterbox, main, serve

__all__ = ["Predictor", "detection_rows", "letterbox", "main", "serve"]

if __name__ == "__main__":
    main()
