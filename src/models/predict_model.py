import joblib
import os

def predict_message(message: str, model_dir: str = "models") -> str:
    """
    Loads saved vectorizer and model to predict if a message is spam or legitimate.
    """
    tfidf_path = os.path.join(model_dir, "tfidf_vectorizer.pkl")
    model_path = os.path.join(model_dir, "spam_classifier_nb.pkl")

    if not os.path.exists(tfidf_path) or not os.path.exists(model_path):
        raise FileNotFoundError("Run train_model.py first to generate model files.")

    tfidf = joblib.load(tfidf_path)
    model = joblib.load(model_path)

    # Vectorize input message
    message_tfidf = tfidf.transform([message])
    prediction = model.predict(message_tfidf)
    
    # 0 = legitimate (ham), 1 = spam
    return "spam" if prediction[0] == 1 else "legitimate"

if __name__ == "__main__":
    test_msg_1 = "WINNER! You have won a free iPhone. Reply YES to claim!"
    test_msg_2 = "Hey, are we still meeting for lunch later?"
    print(f"Message: '{test_msg_1}' --> Prediction: {predict_message(test_msg_1)}")
    print(f"Message: '{test_msg_2}' --> Prediction: {predict_message(test_msg_2)}")