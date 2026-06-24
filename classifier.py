"""
Project 2: Data Classification Using AI
-----------------------------------------
Goal: Build a basic classification model using a small dataset (Iris).

Pipeline (matches the project brief):
1. Load and understand a dataset
2. Split data into training and testing sets
3. Apply a simple classification algorithm
4. Evaluate the model

Key Skills demonstrated: data handling, supervised learning basics, model training.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure the images directory always exists relative to this file's project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES_DIR = os.path.join(PROJECT_ROOT, "images")
os.makedirs(IMAGES_DIR, exist_ok=True)
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


def load_and_understand_data():
    """Step 1: Load and understand the dataset."""
    iris = load_iris(as_frame=True)
    df = iris.frame
    df["species"] = df["target"].map(
        {i: name for i, name in enumerate(iris.target_names)}
    )

    print("=" * 60)
    print("STEP 1: LOAD AND UNDERSTAND THE DATASET")
    print("=" * 60)
    print(f"\nShape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nClass distribution:\n{df['species'].value_counts()}")
    print(f"\nFirst 5 rows:\n{df.head()}")
    print(f"\nSummary statistics:\n{df.describe()}")

    return df, iris


def split_data(df):
    """Step 2: Split data into training and testing sets."""
    print("\n" + "=" * 60)
    print("STEP 2: SPLIT DATA INTO TRAIN / TEST SETS")
    print("=" * 60)

    feature_cols = [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
    ]
    X = df[feature_cols]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training samples: {X_train.shape[0]}")
    print(f"Testing samples:  {X_test.shape[0]}")

    return X_train, X_test, y_train, y_test, feature_cols


def train_model(X_train, y_train, algorithm="knn"):
    """Step 3: Apply a simple classification algorithm."""
    print("\n" + "=" * 60)
    print(f"STEP 3: TRAIN CLASSIFICATION MODEL ({algorithm.upper()})")
    print("=" * 60)

    if algorithm == "knn":
        model = KNeighborsClassifier(n_neighbors=5)
    elif algorithm == "tree":
        model = DecisionTreeClassifier(max_depth=3, random_state=42)
    else:
        raise ValueError("algorithm must be 'knn' or 'tree'")

    model.fit(X_train, y_train)
    print(f"Model trained: {model}")
    return model


def evaluate_model(model, X_test, y_test, target_names):
    """Step 4: Evaluate the trained model."""
    print("\n" + "=" * 60)
    print("STEP 4: EVALUATE MODEL")
    print("=" * 60)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\nAccuracy: {acc:.2%}")
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=target_names)}")

    cm = confusion_matrix(y_test, y_pred)
    print(f"Confusion Matrix:\n{cm}")

    return y_pred, acc, cm


def plot_confusion_matrix(cm, target_names, save_path=None):
    if save_path is None:
        save_path = os.path.join(IMAGES_DIR, "confusion_matrix.png")
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
    )
    plt.title("Confusion Matrix - Iris Classification")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\nSaved confusion matrix plot to {save_path}")
    plt.close()


def plot_feature_pairplot(df, save_path=None):
    if save_path is None:
        save_path = os.path.join(IMAGES_DIR, "feature_pairplot.png")
    plot_df = df.drop(columns=["target"])
    sns.pairplot(plot_df, hue="species", palette="Set2", diag_kind="kde")
    plt.savefig(save_path, dpi=150)
    print(f"Saved feature pairplot to {save_path}")
    plt.close()


def predict_new_sample(model, sample, target_names):
    """Use the trained model to classify a brand-new flower measurement."""
    pred = model.predict([sample])[0]
    proba = model.predict_proba([sample])[0]
    print(f"\nNew sample {sample} -> Predicted species: {target_names[pred]}")
    print(f"Class probabilities: {dict(zip(target_names, proba.round(3)))}")
    return target_names[pred]


def main():
    df, iris = load_and_understand_data()
    X_train, X_test, y_train, y_test, feature_cols = split_data(df)
    model = train_model(X_train, y_train, algorithm="knn")
    y_pred, acc, cm = evaluate_model(model, X_test, y_test, iris.target_names)

    plot_confusion_matrix(cm, iris.target_names)
    plot_feature_pairplot(df)

    # Try predicting a brand-new, unseen flower
    predict_new_sample(model, [5.1, 3.5, 1.4, 0.2], iris.target_names)

    print("\n✅ Project 2 pipeline complete.")


if __name__ == "__main__":
    main()
