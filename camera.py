"""Show the predicted age of each face on the webcam. Press q to quit."""
import argparse
import time

import cv2

from drawing import draw_ages
from predictor import AgePredictor


# Some cameras, macOS ones especially, return nothing while they warm up.
READ_TIMEOUT = 5.0


def read_frame(capture, timeout=READ_TIMEOUT):
    """Return the next frame, or None if none arrives within timeout seconds."""
    deadline = time.monotonic() + timeout
    while True:
        ok, frame = capture.read()
        if ok:
            return frame
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="camera number, default 0")
    args = parser.parse_args()

    predictor = AgePredictor()
    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise SystemExit(f"Can't open camera {args.camera}")
    try:
        while True:
            frame = read_frame(capture)
            if frame is None:
                print(f"No picture from camera {args.camera}. Try another one with --camera 1")
                break
            draw_ages(frame, predictor.predict(frame))
            cv2.imshow("Face Age Prediction", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
