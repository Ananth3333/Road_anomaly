import cv2
import csv
import os
import time

import config


class PostProcessor:

    def __init__(self, labels):

        self.labels = labels

        os.makedirs(config.SNAPSHOT_DIR, exist_ok=True)

        if not os.path.exists(config.LOG_FILE):

            with open(config.LOG_FILE, "w", newline="") as f:

                writer = csv.writer(f)

                writer.writerow(
                    ["timestamp", "label", "confidence"]
                )

    def process(self, frame, boxes, classes, scores, count):

        height, width, _ = frame.shape

        for i in range(count):

            score = scores[i]

            if score < config.CONFIDENCE_THRESHOLD:
                continue

            ymin, xmin, ymax, xmax = boxes[i]

            xmin = int(xmin * width)
            xmax = int(xmax * width)
            ymin = int(ymin * height)
            ymax = int(ymax * height)

            class_id = int(classes[i])
            label = self.labels.get(class_id, "unknown")

            cv2.rectangle(
                frame,
                (xmin, ymin),
                (xmax, ymax),
                (0, 255, 0),
                2
            )

            text = f"{label}: {score:.2f}"

            cv2.putText(
                frame,
                text,
                (xmin, ymin - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

            self.log(label, score)

            if config.SAVE_SNAPSHOTS:
                self.save_snapshot(frame, label)

        return frame

    def log(self, label, score):

        with open(config.LOG_FILE, "a", newline="") as f:

            writer = csv.writer(f)

            writer.writerow([
                time.time(),
                label,
                score
            ])

    def save_snapshot(self, frame, label):

        filename = f"{config.SNAPSHOT_DIR}/{label}_{int(time.time())}.jpg"

        cv2.imwrite(filename, frame)
