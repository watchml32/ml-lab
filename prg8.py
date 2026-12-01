import numpy as np 
from sklearn.linear_model import Perceptron 
from sklearn.metrics import accuracy_score 
X = np.array([[0,0],[0,1],[1,0],[1,1]]) 
y = np.array([0,1,1,0]) 
model = Perceptron(max_iter=1000) 
model.fit(X, y) 
y_pred = model.predict(X) 
print("Pred:", y_pred) 
print("Accuracy:", accuracy_score(y, y_pred))