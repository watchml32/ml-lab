import matplotlib.pyplot as plt 
from sklearn.datasets import load_iris 
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import StandardScaler 
from sklearn.neural_network import MLPClassifier 
X, y = load_iris(return_X_y=True) 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2) 
scaler = StandardScaler() 
X_train = scaler.fit_transform(X_train) 
X_test = scaler.transform(X_test) 
sizes = [2,4,6,8,10,15,20,30] 
train_err, test_err = [], [] 
for s in sizes: 
    model = MLPClassifier(hidden_layer_sizes=(s,), max_iter=5000, learning_rate_init=0.001) 
    model.fit(X_train, y_train) 
    train_err.append(1 - model.score(X_train, y_train)) 
    test_err.append(1 - model.score(X_test, y_test)) 
    print(s, train_err[-1], test_err[-1]) 
plt.plot(sizes, train_err, label="Train Error") 
plt.plot(sizes, test_err, label="Test Error") 
plt.legend() 
plt.grid() 
plt.show()