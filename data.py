import numpy as np
import pandas as pd
from tensorflow.keras.datasets import mnist

# Load MNIST dataset
(x_train, y_train), (_, _) = mnist.load_data()

# Take first 200 samples
x_sample = x_train[:200]
y_sample = y_train[:200]

# Flatten images to 1D arrays
x_flat = x_sample.reshape(200, 28*28)

# Combine label and pixels
data = np.column_stack((y_sample, x_flat))

# Create a DataFrame
columns = ['label'] + [f'pixel{i}' for i in range(1, 785)]
df = pd.DataFrame(data, columns=columns)

# Save to CSV
df.to_csv('mnist_200.csv', index=False)
print("CSV file 'mnist_200.csv' created with 200 samples")
