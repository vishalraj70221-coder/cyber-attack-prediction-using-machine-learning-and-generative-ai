# src/train_svm.py
import pandas as pd
import joblib
import os
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

def load_data(path='data/processed/train_processed.csv'):
    df = pd.read_csv(path, parse_dates=['timestamp'])
    X = df.drop(columns=['label','timestamp'], errors='ignore')
    y = df['label'].astype(int)
    return X, y

def load_test_data(path='data/processed/test_processed.csv'):
    df = pd.read_csv(path, parse_dates=['timestamp'])
    X = df.drop(columns=['label','timestamp'], errors='ignore')
    y = df['label'].astype(int)
    return df, X, y

def train_svm(X, y):
    model = SVC(kernel="rbf", C=1.0, probability=True)
    model.fit(X, y)
    return model

if __name__ == "__main__":
    print("Loading training data...")
    X, y = load_data()

    print("Training SVM...")
    model = train_svm(X, y)

    print("Evaluating on test set...")
    df_test, X_test, y_test = load_test_data()

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    try:
        auc = roc_auc_score(y_test, y_prob)
        print("\nROC AUC:", auc)
    except:
        print("\nROC AUC could not be computed.")

    # Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/svm_model.pkl")
    print("\nSaved svm_model.pkl")

    # Save predictions to CSV for plotting
    df_test["y_pred"] = y_pred
    df_test["y_prob"] = y_prob
    df_test.to_csv("data/processed/test_with_preds.csv", index=False)
    print("Saved test_with_preds.csv")
