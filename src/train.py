import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from preprocess import load_data, preprocess, train_test_split_data

# Load & preprocess
df = load_data()
X, y = preprocess(df)
X_train, X_test, y_train, y_test = train_test_split_data(X, y)

# Start MLflow run
with mlflow.start_run():
    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predictions & metrics
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)

    # Log parameters, metrics, model
    mlflow.log_param("model_type", "LinearRegression")
    mlflow.log_metric("mse", mse)
    mlflow.sklearn.log_model(model, "model")  # saved in mlruns/<run_id>/artifacts/model

    print("✅ Training complete. MSE:", mse)
    print("MLflow run info:", mlflow.active_run().info.run_id)
