from preprocessing import load_data
from model import train
from visualization import show_result
import warnings
warnings.filterwarnings("ignore")
# define constants
INPUT_SHAPE = (66, 200, 3)
EPOCH = 15
BATCH_SIZE = 64

# load dataset
x_train, x_test, y_train, y_test = load_data("data/Data_Collection/driving_log.csv")

#Train model using training data and validate using test data
H = train(x_train, x_test, y_train, y_test, EPOCH, BATCH_SIZE, INPUT_SHAPE)

#Visualize training data results
show_result(H, EPOCH)