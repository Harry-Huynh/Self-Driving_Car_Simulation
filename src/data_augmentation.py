import cv2
import numpy as np
import random

# augmentations functions
"""
Randomly flips the image horizontally
This simulates driving in the opposite direction
and adjusts the steering angle accordingly.
"""
def random_flip(img, steering):
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
        steering = -steering
    return img, steering

"""
Adjust brightness of the image randomly
This helps the model generalize the different lighting
conditions(sunny, cloudy, shadows, etc)
"""
def random_brightness(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    ratio = 1.0 + (random.random() - 0.5)
    hsv[:, :, 2] = hsv[:, :, 2] * ratio
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

"""
Randomly shift (pans) the image horizontally/vertically
This simulates the car being slightly off-center on the road
"""
def random_pan(img):
    h , w = img.shape[:2]
    x = int(w * 0.1 * (random.random() - 0.5))
    y = int(h * 0.1 * (random.random() - 0.5))

    matrix = np.float32([[1, 0, x], [0, 1, y]])
    return cv2.warpAffine(img, matrix, (w, h))

"""
Randomly zooms into the image 
This helps simulate the car being closer/further from objects
"""
def random_zoom(img):
    scale = 1 + (random.random() * 0.2)
    h, w = img.shape[:2]
    img = cv2.resize(img, None, fx=scale, fy=scale)
    return img[0:h, 0:w]

"""
Applies a combination of random augmentations
This increases dataset diversity and prevents overfitting
"""
def augment(img, steering):
    if random.random() < 0.5:
        img = random_pan(img)
    
    if random.random() < 0.5:
        img = random_zoom(img)

    if random.random() < 0.5:
        img = random_brightness(img)

    img, steering = random_flip(img, steering)

    return img, steering