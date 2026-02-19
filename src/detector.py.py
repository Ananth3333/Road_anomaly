import numpy as np
import cv2

from tflite_runtime.interpreter import Interpreter, load_delegate

import config


class CoralDetector:

    def __init__(self):

        self.interpreter = Interpreter(
            model_path=config.MODEL_PATH,
            experimental_delegates=[
                load_delegate("libedgetpu.so.1")
            ]
        )

        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

    def preprocess(self, frame):

        img = cv2.resize(
            frame,
            (config.INPUT_WIDTH, config.INPUT_HEIGHT)
        )

        img = np.expand_dims(img, axis=0)

        img = img.astype(np.uint8)

        return img

    def detect(self, frame):

        input_data = self.preprocess(frame)

        self.interpreter.set_tensor(
            self.input_details[0]['index'],
            input_data
        )

        self.interpreter.invoke()

        boxes = self.interpreter.get_tensor(
            self.output_details[0]['index'])[0]

        classes = self.interpreter.get_tensor(
            self.output_details[1]['index'])[0]

        scores = self.interpreter.get_tensor(
            self.output_details[2]['index'])[0]

        count = int(self.interpreter.get_tensor(
            self.output_details[3]['index'])[0])

        return boxes, classes, scores, count
