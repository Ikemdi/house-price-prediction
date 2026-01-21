# model/model_building.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# 1. Load the dataset
# Assuming data.csv is in the root folder, so we go up one level
try:
    df = pd.read_csv('../data.csv')
except FileNotFoundError:
    # Fallback if running from the root directory
    df = pd.read_csv('data.csv')

# 2. Feature Selection
# We select 6 features + the target variable 'SalePrice'
selected_features = ['OverallQual', 'GrLivArea', 'GarageCars',
                     'FullBath', 'YearBuilt', 'Neighborhood']
target = 'SalePrice'

# Filter dataset
df = df[selected_features + [target]].copy()

# 3. Data Preprocessing
# a. Handling missing values
# Random Forest can handle some missingness, but good practice to fill them.
# For simplicity, we drop rows with missing values (or you could fill with .fillna)
df.dropna(inplace=True)

# Split into X (features) and y (target)
X = df[selected_features]
y = df[target]

# Define which columns are categorical and which are numerical
categorical_cols = ['Neighborhood']
numerical_cols = ['OverallQual', 'GrLivArea', 'GarageCars', 'FullBath', 'YearBuilt']

# b. & c. & d. Feature Scaling and Encoding
# We create a preprocessor using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols), # Scale numbers
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols) # Encode text
    ])

# 4. Implement Algorithm (Random Forest)
# We bundle preprocessing and modeling into a Pipeline
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# 5. Train the Model
print("Training the model...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model_pipeline.fit(X_train, y_train)

# 6. Evaluate the Model
y_pred = model_pipeline.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("--------------------------------")
print("Model Evaluation Metrics:")
print(f"MAE:  ${mae:,.2f}")
print(f"RMSE: ${rmse:,.2f}")
print(f"R² Score: {r2:.4f}")
print("--------------------------------")

# 7. Save the trained model
# This saves the entire pipeline (scaler + encoder + model)
joblib.dump(model_pipeline, 'house_price_model.pkl')
print("Model saved as 'house_price_model.pkl'")