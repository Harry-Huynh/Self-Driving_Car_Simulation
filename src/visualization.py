import matplotlib.pyplot as plt
import numpy as np
# --------------------------------------------------
# Visualizes training results (loss and MAE)
# Helps evaluate model performance over epochs
# --------------------------------------------------
def show_result(H, epochs):
  plt.subplot(121)
  plt.plot(np.arange(epochs), H.history['loss'], label='train_loss')
  plt.plot(np.arange(epochs), H.history['val_loss'], label='val_loss')
  plt.xlabel('Epoch')
  plt.ylabel('Loss')
  plt.legend()
  plt.title('Loss')

  plt.subplot(122)
  plt.plot(np.arange(epochs), H.history['mae'], label='train_mae')
  plt.plot(np.arange(epochs), H.history['val_mae'], label='val_mae')
  plt.xlabel('Epoch')
  plt.ylabel('MAE')
  plt.legend()
  plt.title('MAE')
  
  plt.show()
  