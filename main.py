import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

np.random.seed(0)
X = np.random.rand(100, 1)
y = 3 * X + 2 + np.random.randn(100, 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")

plt.scatter(X, y, label="Original Data")
plt.plot(X, model.predict(X), label="Predicted Line", color="red")
plt.legend()
plt.show()

X_new = np.array([[0.5], [1.5]])
y_new = model.predict(X_new)
print(f"Predicted values for new data: {y_new}")

y_train_pred = model.predict(X_train)
plt.scatter(X_train, y_train, label="Training Data")
plt.plot(X_train, y_train_pred, label="Training Predictions", color="green")
plt.legend()
plt.show()

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

models = [DecisionTreeRegressor(), RandomForestRegressor(), SVR()]
for model in models:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"{model.__class__.__name__}: {mean_squared_error(y_test, y_pred)}")

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
print(f"Scaled Data MSE: {mean_squared_error(y_test, y_pred)}")

from sklearn.decomposition import PCA
pca = PCA(n_components=1)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

model = LinearRegression()
model.fit(X_train_pca, y_train)
y_pred = model.predict(X_test_pca)
print(f"PCA Data MSE: {mean_squared_error(y_test, y_pred)}")