from sklearn.datasets import load_iris 
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import StandardScaler 
from sklearn.neural_network import MLPClassifier 
from sklearn.metrics import accuracy_score 
X, y = load_iris(return_X_y=True) 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2) 
scaler = StandardScaler() 
X_train = scaler.fit_transform(X_train) 
X_test = scaler.transform(X_test) 
sgd = MLPClassifier(hidden_layer_sizes=(10,), solver='sgd', momentum=0, max_iter=3000) 
sgd.fit(X_train, y_train) 
print("SGD Accuracy:", accuracy_score(y_test, sgd.predict(X_test))) 
mom = MLPClassifier(hidden_layer_sizes=(10,), solver='sgd', momentum=0.9, 
max_iter=3000) 
mom.fit(X_train, y_train) 
print("Momentum Accuracy:", accuracy_score(y_test, mom.predict(X_test)))