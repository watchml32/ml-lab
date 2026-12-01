from sklearn.datasets import load_digits 
from sklearn.model_selection import train_test_split 
from sklearn.neural_network import MLPClassifier 
from sklearn.metrics import accuracy_score 
X, y = load_digits(return_X_y=True)  
X = X / 16.0 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2) 
model = MLPClassifier(hidden_layer_sizes=(64,), max_iter=500) 
model.fit(X_train, y_train) 
y_pred = model.predict(X_test)  
print("Accuracy:", accuracy_score(y_test, y_pred))  
print("Predicted:", model.predict(X_test[:1])[0])