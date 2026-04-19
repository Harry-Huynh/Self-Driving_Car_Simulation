from keras import Sequential, layers
from keras.models import save_model

def train(x_train, x_test, y_train, y_test, epochs, batch_size=128, input_shape=(66,200,3)):
  print("[INFO] Training model...")
  
  model = Sequential([
    layers.Conv2D(24, (5,5), strides=(2,2), activation='relu', input_shape=input_shape),
    layers.BatchNormalization(),

    layers.Conv2D(36, (5,5), strides=(2,2), activation='relu'),
    layers.Conv2D(48, (5,5), strides=(2,2), activation='relu'),
    layers.BatchNormalization(),
    
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.BatchNormalization(),
    
    layers.Flatten(),
    layers.Dense(100, activation='relu'),
    layers.Dense(50, activation='relu'),
    layers.Dense(10, activation='relu'),
    layers.Dense(1)
  ])
  
  model.compile(optimizer='adam', loss='mse', metrics=['mae'])
  
  H = model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=epochs, batch_size=batch_size)
  
  save_model(model, "src/model.h5")
  
  return H
  
  