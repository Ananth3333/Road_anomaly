import cv2
import time

from src.camera import Camera
from src.detector import CoralDetector
from src.postprocess import PostProcessor
from src.utils import load_labels

import config


def main():

    labels = load_labels(config.LABELS_PATH)

    camera = Camera()
    detector = CoralDetector()
    processor = PostProcessor(labels)

    prev_time = time.time()

    while True:

        ret, frame = camera.read()

        if not ret:
            print("Camera error")
            break

        boxes, classes, scores, count = detector.detect(frame)

        frame = processor.process(frame, boxes, classes, scores, count)

        current_time = time.time()
        fps = 1 / (current_time - prev_time)
        prev_time = current_time

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Coral TPU Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
