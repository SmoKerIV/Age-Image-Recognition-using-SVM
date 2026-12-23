"""Show the predicted age of each face on the webcam. Press q to quit."""
import argparse

import cv2

from drawing import draw_ages
from predictor import AgePredictor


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
            ok, frame = capture.read()
            if not ok:
                print("Error reading frame. Exiting...")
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
