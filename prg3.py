import pandas as pd 
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import StandardScaler 
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report 
# Load data 
df = pd.read_csv(r"C:\Users\ASUS\OneDrive\Desktop\ML Lab\breast-cancer.csv") 
# Features & Target 
X = df.drop(['class'], axis=1) 
x = pd.get_dummies(X, drop_first=True)
y = df['class'] 
# Split 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2) 
# Scale 
sc = StandardScaler() 
X_train = sc.fit_transform(X_train) 
X_test = sc.transform(X_test) 
# Model 
model = LogisticRegression(max_iter=1000) 
model.fit(X_train, y_train) 
# Predict 
y_pred = model.predict(X_test) 
# Output 
print("Accuracy:", accuracy_score(y_test, y_pred)) 
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred)) 
print("Report:\n", classification_report(y_test, y_pred))