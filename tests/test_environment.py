import cv2


def test_opencv_is_version_5():
    major = int(cv2.__version__.split(".")[0])
    assert major >= 5, f"OpenCV 5 required, found {cv2.__version__} at {cv2.__file__}"


def test_required_opencv_modules_present():
    assert hasattr(cv2, "aruco")
    assert hasattr(cv2, "dnn")
    assert hasattr(cv2, "FaceDetectorYN")
