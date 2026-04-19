import pandas as pd
import matplotlib.pyplot as plt
# Load the dataset
df = pd.read_csv("data/Data_Collection/driving_log.csv")

# plot a histogram of the steering angle values
plt.hist(df.iloc[:, 3], bins=20)

#Add a title to the plot for clarity
plt.title("Steering Angle Distribution")

#Display histogram
plt.show()