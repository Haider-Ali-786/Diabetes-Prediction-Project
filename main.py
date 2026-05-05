# Diabetes Prediction using Logistic Regression

# Step 1: Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Step 2: Load dataset
data = pd.read_csv("diabetes .csv")

print(data.head())
print(data.shape)

# Step 3: Features & Target
if "Unnamed: 0" in data.columns:
    data = data.drop("Unnamed: 0", axis=1)  

X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# Step 4: Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 5: Model create
model = LogisticRegression(max_iter=1000)

# Step 6: Train
model.fit(X_train, y_train)

# Step 7: Prediction
y_pred = model.predict(X_test)

# Step 8: Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.4f}")

# Step 9: Sample test
sample = [[2, 120, 70, 20, 79, 25.0, 0.5, 30]]
result = model.predict(sample)

# Step 10: Output
if result[0] == 1:
    print("High Risk: Diabetes")
else:
    print("Low Risk: No Diabetes")