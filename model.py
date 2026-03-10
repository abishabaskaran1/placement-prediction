import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# Load dataset
data = pd.read_csv("collegePlace.csv")

# Encode categorical columns
le_gender = LabelEncoder()
le_stream = LabelEncoder()

data['Gender'] = le_gender.fit_transform(data['Gender'])
data['Stream'] = le_stream.fit_transform(data['Stream'])

# Features and target
X = data.drop("PlacedOrNot", axis=1)
y = data["PlacedOrNot"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------- Algorithm 1 --------
lr = LogisticRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_acc = accuracy_score(y_test, lr_pred)

# -------- Algorithm 2 --------
dt = DecisionTreeClassifier()
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
dt_acc = accuracy_score(y_test, dt_pred)

# -------- Algorithm 3 --------
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

# Print accuracies
print("Logistic Regression Accuracy:", lr_acc)
print("Decision Tree Accuracy:", dt_acc)
print("Random Forest Accuracy:", rf_acc)

# Save best model
best_model = rf
pickle.dump(best_model, open("model.pkl", "wb"))