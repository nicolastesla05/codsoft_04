import os
from src.data.make_dataset import load_and_preprocess
from src.features.build_features import build_features
from src.models.train_model import train_and_evaluate
from src.models.predict_model import predict_message

def main():
    print("--- SMS Spam Detection Pipeline ---")
    
    # 1. Paths
    raw_data_path = os.path.join("data", "raw", "spam.csv")
    processed_data_path = os.path.join("data", "processed", "processed_spam.csv")
    models_dir = "models"
    
    # Check if raw data exists
    if not os.path.exists(raw_data_path):
        print(f"Error: {raw_data_path} not found. Please place dataset in data/raw folder.")
        return

    # 2. Data Processing
    print("\n[1/4] Processing raw dataset...")
    load_and_preprocess(raw_data_path, processed_data_path)
    
    # 3. Feature Engineering
    print("\n[2/4] Engineering features (TF-IDF)...")
    X_train, X_test, y_train, y_test = build_features(processed_data_path, models_dir)
    
    # 4. Model Training & Evaluation
    print("\n[3/4] Training and evaluating models...")
    train_and_evaluate(X_train, y_train, X_test, y_test, models_dir)

    # 5. Prediction Showcase
    print("\n[4/4] Testing model predictions...")
    spam_sample = "Congratulations! You've been selected to receive a free gift card. Text 'WIN' to 12345."
    ham_sample = "Hey mom, I'll be home late tonight for dinner. Love you!"
    
    print(f"Msg: '{spam_sample}' -> Class: {predict_message(spam_sample)}")
    print(f"Msg: '{ham_sample}' -> Class: {predict_message(ham_sample)}")
    print("\nPipeline completed successfully!")

if __name__ == "__main__":
    main()