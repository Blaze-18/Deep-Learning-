"""
    Consider the following prediction task. 
    Building FCFNNs for solving the following equations:
        i.​ y = 5x + 10
        ii.​ y = 3x2 + 5x + 10
        iii.​ y = 4x3 + 3x2 + 5x + 10
        
    Before creating a neural network model and training it to produce predictions on these equations
    we need to first prepare the data.
    In case of predicting equations the data preparation steps are:
        1. Generate Data (x and y values + noise)
        2. Split them into train test and validation set using sklearn
        3. Standarize the data using StandardScaler()
        4. Check if everything its correct

Example equation: y = 4x^3 + 3x^2 + 5x + 10
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Step1: Generate Data
x = np.linspace(-10,10, 100).reshape(-1,1)
y = 4*x**3 + 3*x**2 + 5*x + 10 + np.random.normal(0, 100, (100, 1) )

#Step2: Split into train test and val
# First select portions (train = 6, test = 20, val = 20)
x_train, x_temp, y_train, y_temp = train_test_split(x,y, test_size=0.4,random_state=42)
x_test, x_val, y_test, y_val = train_test_split(x_temp,y_temp, test_size = 0.5, random_state=42)

# Step3: Standardize values (Can be also done inside )
x_std = StandardScaler()
y_std = StandardScaler()

# Standardizing train data
x_train = x_std.fit_transform(x_train) # fit + transform
x_test = x_std.transform(x_test) # only transform
x_val = x_std.transform(x_val)# only transform

# standardizing test data
y_train = y_std.fit_transform(y_train) # fit + transform 
y_test = y_std.transform(y_test) # only transform
y_val = y_std.transform(y_val)# only transform

# Step4: Check with visualization
import matplotlib.pyplot as plt

# Visualization
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(x, y, color='blue', alpha=0.5, label='Original Data')
plt.title("Original Data (Raw Scale)")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()

plt.subplot(1,2,2)
plt.scatter(x_train, y_train, color='red', label="Scaled Train Data")
plt.title("Standardized Equation Data")
plt.xlabel("X (standardized)")
plt.ylabel("Y (standardized)")
plt.legend()
plt.show()
plt.savefig('comparison1.png')

print(f"Mean of x_train: {x_train.mean():.2f}") # Should be 0
print(f"Std of x_train: {x_train.std():.2f}")   # Should be 1


