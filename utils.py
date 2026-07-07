import cv2
import numpy as np

def preprocess_image(image, size = 512):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) 
    image = cv2.resize(image, (size, size))
    image = image.astype(np.float32)
    image = image / 127.5 - 1.0 
    image = np.expand_dims(image, axis=0)
    return image

def postprocess_image(output):
    output = output.squeeze()
    output = (output + 1.0)/2.0
    output = np.clip(output, 0, 1)
    output = (output*255).astype(np.uint8)
    output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
    return output
