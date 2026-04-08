# Name: Mohammed Fathi Ali Alsheef
# ID: 2240003937

# ---------------------------
# 1. Import Libraries
# ---------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

# ---------------------------
# 2. Load Dataset
# ---------------------------
df = pd.read_csv("USA_Housing.csv")

print(df.head())
print(df.info())

# ---------------------------
# 3. Data Analysis
# ---------------------------
sns.pairplot(df)
plt.show()

sns.heatmap(df.corr(), annot=True)
plt.show()

# ---------------------------
# 4. Define Features and Target
# ---------------------------
X = df[['Avg. Area Income',
        'Avg. Area House Age',
        'Avg. Area Number of Rooms',
        'Avg. Area Number of Bedrooms',
        'Area Population']]

y = df['Price']

# ---------------------------
# 5. Split Data
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42)

# ---------------------------
# 6. Train Model
# ---------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# ---------------------------
# 7. Predictions
# ---------------------------
predictions = model.predict(X_test)

# ---------------------------
# 8. Evaluation
# ---------------------------
print("MAE:", metrics.mean_absolute_error(y_test, predictions))
print("MSE:", metrics.mean_squared_error(y_test, predictions))
print("RMSE:", np.sqrt(metrics.mean_squared_error(y_test, predictions)))

# ---------------------------
# 9. Visualization
# ---------------------------
plt.scatter(y_test, predictions)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")
plt.show()