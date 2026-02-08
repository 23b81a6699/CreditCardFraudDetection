from src.data_preprocessing import preprocess_data
from src.train_model import train_models, save_model
from src.evaluate_model import evaluate_models
import joblib
import os

def main():

    X_train, X_test, y_train, y_test, scaler = preprocess_data(
        "data/creditcard.csv"
    )

    models = train_models(X_train, y_train)

    evaluate_models(models, X_test, y_test)

    best_model = models["XGBoost"]

    os.makedirs("models", exist_ok=True)

    # Save model
    joblib.dump(best_model, "models/model.pkl")

    # 🔥 Save scaler (IMPORTANT)
    joblib.dump(scaler, "models/scaler.pkl")

    print("✅ Model and Scaler saved successfully!")


if __name__ == "__main__":
    main()
