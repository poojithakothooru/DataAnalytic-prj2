import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("customer_churn.csv")

# Remove missing values
data = data.dropna()

# Visualize churn
sns.countplot(x="Churn", data=data)
plt.show()

# Convert categorical data
label_encoder = LabelEncoder()

data["Gender"] = label_encoder.fit_transform(data["Gender"])
data["InternetService"] = label_encoder.fit_transform(data["InternetService"])
data["ContractType"] = label_encoder.fit_transform(data["ContractType"])
data["Churn"] = label_encoder.fit_transform(data["Churn"])

# Features and target
X = data.drop(["CustomerID", "Churn"], axis=1)
y = data["Churn"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))