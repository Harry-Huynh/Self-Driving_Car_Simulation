import cv2
import numpy as np
import pandas as pd
from data_augmentation import augment
from sklearn.model_selection import train_test_split
import os

"""
Balances the dataset by reducing straight driving data
Too many near-zero steering angles can bias the model
"""
def balance_data(data, keep_prob=0.3):
    remove_list = []
    
    for i in range(len(data)):
        steering = float(data.iloc[i][3])
        
        if abs(steering) < 0.05:
            if np.random.rand() > keep_prob:
                remove_list.append(i)
                
    print(f"[INFO] Removing {len(remove_list)} samples...")

    data = data.drop(remove_list)
    print(f"[INFO] Remaining samples: {len(data)}")

    return data

"""
Apply Gaussian blur to reduce noise in the image
"""
def gaussian_blur(img):
    return cv2.GaussianBlur(img, (3, 3), 0)

"""
crop image to remove unnnecessary region (sky, car hood)
Focuses only on the road
"""
def crop_image(img):
    return img[60:135, :, :]

"""
Resize image to match model input size
"""
def resize_image(img):
    return cv2.resize(img, (200, 66))

"""
convert image from RGB to YUV color space 
YUV helps highlight lane features better
"""
def convert_to_yuv(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2YUV)

"""
Normalize pixel values to range[0, 1]
Helps improve neural network training stability
"""
def normalize_image(img):
    return img/255

"""
Full preprocessing pipeline
Applies all transformations step by step by step
"""
def preprocess(img):
    img = crop_image(img)
    img = convert_to_yuv(img)
    img = gaussian_blur(img)
    img = resize_image(img)
    img = normalize_image(img)

    return img

"""
Applies augmentation to training data
Increases dataset diversity to prevent overfitting
"""
def augment_training_data(x_train, y_train, probability=0.8):
    x_aug = []
    y_aug = []

    for img, steering in zip(x_train, y_train):
        if np.random.rand() < probability:
            img, steering = augment(img, steering)

        x_aug.append(img)
        y_aug.append(steering)

    return np.array(x_aug), np.array(y_aug)

"""
Loads dataset, balances it, augments it, and preprocesses it 
Returns training and testing sets
"""
def load_data(csv_path):
    print("[INFO] Data is being processed...")
    
    data = pd.read_csv(csv_path)

    data = balance_data(data, keep_prob=0.4)
    
    images_list = []
    steering_list = []

    for i in range (len(data)):
        img_path = data.iloc[i][0]      
        steering  = float(data.iloc[i][3])

        # Extract filename and rebuild correct path
        filename = os.path.basename(img_path)
        img_path = os.path.join("data/Data_Collection/IMG", filename)

        img = cv2.imread(img_path)
        
        images_list.append(img)
        steering_list.append(steering)

    x = np.array(images_list)
    y = np.array(steering_list)
    
    #Split dataset into training and testing data
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )
    #Apply augmentation only on training data
    x_train, y_train = augment_training_data(x_train, y_train)
    
    #Preprocess all images
    x_train = np.array([preprocess(img) for img in x_train])
    x_test  = np.array([preprocess(img) for img in x_test])

    return x_train, x_test, y_train, y_test