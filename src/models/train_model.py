from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
import os

def train_and_evaluate(X_train, y_train, X_test, y_test, model_dir: str):
    """
    Trains models with different algorithms and evaluates performance.
    Saves the best model (using Naive Bayes as primary choice).
    """

    # Model 1: Multinomial Naive Bayes
    print("Training Multinomial Naive Bayes...")
    nb_model = MultinomialNB()
    nb_model.fit(X_train, y_train)
    y_pred_nb = nb_model.predict(X_test)
    print("\nNaive Bayes Results:")
    print("Accuracy:", accuracy_score(y_test, y_pred_nb))
    print(classification_report(y_test, y_pred_nb))

    # Model 2: Logistic Regression
    print("Training Logistic Regression...")
    lr_model = LogisticRegression(random_state=42)
    lr_model.fit(X_train, y_train)
    y_pred_lr = lr_model.predict(X_test)
    print("\nLogistic Regression Results:")
    print("Accuracy:", accuracy_score(y_test, y_pred_lr))
    print(classification_report(y_test, y_pred_lr))

    # Model 3: Support Vector Machine (SVC)
    print("Training Suppor Vector Machine...")
    svm_model = SVC(kernel='linear', random_state=42)
    svm_model.fit(X_train, y_train)
    y_pred_svm = svm_model.predict(X_test)
    print("\nSVM Results:")
    print("Accuracy:", accuracy_score(y_test, y_pred_svm))
    print(classification_report(y_test, y_pred_svm))

    # Saving the Naive Bayes model as the preferred model for TF-IDF Text Classification
    os.makedirs(model_dir, exist_ok=True)
    joblib_path = os.path.join(model_dir, "spam_classifier_nb.pkl")
    joblib.dump(nb_model, joblib_path)
    print(f"Naive Bayes model saved successfully to: {joblib_path}")

if __name__ == "__main__":
    from src.features.build_features import build_features
    processed_path = os.path.join("data", "processed", "processed_spam.csv")
    X_train, X_test, y_train, y_test = build_features(processed_path, "models")
    train_and_evaluate(X_train, y_train, X_test, y_test, "models")