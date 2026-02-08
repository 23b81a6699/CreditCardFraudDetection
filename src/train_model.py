from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import joblib
import os

def train_models(X_train, y_train):

    models = {
        "Logistic Regression": LogisticRegression(max_iter=500),

        # Reduce trees to make faster
        "Random Forest": RandomForestClassifier(
            n_estimators=50,
            max_depth=10,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=50,
            max_depth=6,
            learning_rate=0.1,
            eval_metric="logloss",
            use_label_encoder=False
        )
    }

    trained_models = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model

    return trained_models


def save_model(model, path="models/model.pkl"):
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, path)
