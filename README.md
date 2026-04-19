# 🚗 Self-Driving Car Simulation Project

---

## 📌 Project Overview

This project implements a behavioral cloning model for a self-driving car using a neural network. The model is trained to predict steering angles from images captured in the Udacity simulator, allowing the car to drive autonomously.

---

## 🧠 Approach

### 1. Data Collection

- Driving data was collected using the Udacity simulator.
- Images and corresponding steering angles were recorded into a CSV file.

---

### 2. Data Preprocessing

To improve model performance and consistency:

- Cropped images to remove sky and car hood
- Applied Gaussian blur to reduce noise
- Converted images to YUV color space
- Resized images to **(200, 66)**
- Normalized pixel values to range **[0, 1]**

---

### 3. Data Balancing

- Many samples had near-zero steering (driving straight)
- These were reduced using a probability filter to prevent model bias

---

### 4. Data Augmentation

To increase dataset diversity and prevent overfitting:

- Random horizontal flipping (with steering adjustment)
- Random brightness changes
- Random panning (image shifting)
- Random zooming

---

### 5. Model Training

- A neural network was trained using processed images
- Loss and MAE (Mean Absolute Error) were used for evaluation
- Training and validation performance were visualized

---

### 6. Testing (Simulation)

- The trained model (`model.h5`) is loaded
- The simulator sends real-time images
- The model predicts steering angles
- Commands are sent back to control the car
