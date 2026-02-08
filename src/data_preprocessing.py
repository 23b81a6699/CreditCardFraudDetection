import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


def preprocess_data(csv_path):

    df = pd.read_csv(csv_path)

    # Reduce dataset size for faster training
    df = df.sample(n=50000, random_state=42)

    # -----------------------------
    # Create USER-FRIENDLY FEATURES
    # -----------------------------

    df["Transaction_Time"] = df["Time"]
    df["Transaction_Amount"] = df["Amount"]

    # Simulated understandable features (derived)
    df["Transactions_Last_Hour"] = abs(df["V7"]) * 10
    df["Is_International"] = (df["V4"] > 0).astype(int)
    df["Is_Online"] = (df["V10"] < 0).astype(int)

    # Risk level: Low / Medium / High → 0 / 1 / 2
    df["Risk_Level"] = pd.cut(
        abs(df["V14"]),
        bins=[-1, 1, 3, 100],
        labels=[0, 1, 2]
    ).astype(int)

    selected_features = [
        "Transaction_Time",
        "Transaction_Amount",
        "Transactions_Last_Hour",
        "Is_International",
        "Is_Online",
        "Risk_Level"
    ]

    X = df[selected_features]
    y = df["Class"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_scaled, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_resampled,
        y_resampled,
        test_size=0.2,
        random_state=42,
        stratify=y_resampled
    )

    print("✅ Using NON-TECHNICAL USER INPUT FEATURES")
    print(selected_features)

    return X_train, X_test, y_train, y_test, scaler
