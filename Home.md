


```python
## Importing the dependencies
import numpy as np 
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import svm
from sklearn.metrics import accuracy_score 

## Data Collection & Analysis

Loading the data from CSV file to a Pandas DataFrame
parkinsons_data = pd.read_csv("parkinsons.csv")

parkinsons_data.head()

parkinsons_data.shape

parkinsons_data.info()

parkinsons_data.isnull().sum()

parkinsons_data.describe()

## Status Distribution
parkinsons_data['status'].value_counts()
## Data Preprocessing
Separating the features & target

X = parkinsons_data.drop(columns=['name', 'status'], axis=1)
Y = parkinsons_data['status']

X.head()

Y.shape
Splitting the data into Train and Test Data
python
Copy code
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)

## Visualizing the Original/Train/Test sizes
print(X.shape, X_train.shape, X_test.shape)
Data Standardization
scaler = StandardScaler()
scaler.fit(X_train)

X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)

print(X_train)
Model Training
SVM (Support Vector Machine)

model = svm.SVC(kernel='linear')

# Training the SVM model with the training data 
model.fit(X_train, Y_train)
Model Evaluation
Accuracy Score

# Accuracy Score on training data 
X_train_prediction = model.predict(X_train)
training_data_accuracy = accuracy_score(Y_train, X_train_prediction)
print("Training Data Accuracy Score =", training_data_accuracy)

# Accuracy Score on test data 
X_test_prediction = model.predict(X_test)
test_data_accuracy = accuracy_score(Y_test, X_test_prediction)
print("Test Data Accuracy Score =", test_data_accuracy)
Building a Predictive System

# Building a predictive system
# Data of a Parkinson's Disease patient
input_data = (116.68200, 131.11100, 111.55500, 0.01050, 0.00009, 0.00544, 0.00781, 0.01633, 0.05233, 0.48200, 0.02757, 0.03858, 0.03590, 0.08270, 0.01309, 20.65100, 0.429895, 0.825288, -4.443179, 0.311173, 2.342259, 0.332634)

# Changing input data to a numpy array 
input_data_as_array = np.array(input_data)

# Reshape the numpy array
input_data_reshaped = input_data_as_array.reshape(1, -1)

# Standardizing the Data
std_data = scaler.transform(input_data_reshaped)

prediction = model.predict(std_data)
print("The Prediction is =", prediction)  # This matches the actual cond