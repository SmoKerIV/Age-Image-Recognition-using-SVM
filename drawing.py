import cv2


def draw_ages(image, results):
    """Draw a box and the predicted age on every face, in place."""
    size = max(0.6, max(image.shape[:2]) / 1000)
    line = max(2, round(size * 2))
    for (x, y, w, h), age in results:
        cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 0), line)
        cv2.putText(image, f"Age: {age}", (x, max(y - 10, round(25 * size))),
                    cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), line)
