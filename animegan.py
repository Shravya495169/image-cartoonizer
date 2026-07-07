import os
import cv2
import onnxruntime as ort
from utils import preprocess_image, postprocess_image

class AnimeGANV2:
    def __init__(self, model_path):
        print("path:", model_path)
        print("Exists:", os.path.exists(model_path))

        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def infer(self, image):
        img = preprocess_image(image)
        output = self.session.run(None, {self.input_name: img})[0]
        print("Input shape :", img.shape)
        print("Output shape:", output.shape)

        return postprocess_image(output)

