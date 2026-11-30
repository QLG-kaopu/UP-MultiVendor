"""Compatibility entry point for publishing YOLO26s detection packages."""

if __package__:
    from .package_yolo26 import build as build_package
    from .package_yolo26 import main
else:
    from package_yolo26 import build as build_package
    from package_yolo26 import main


def build(checkpoint, expected_sha, config, source, output):
    return build_package(
        checkpoint, expected_sha, config, source, output, task="detect"
    )


if __name__ == "__main__":
    main("detect")
