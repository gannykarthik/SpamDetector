import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC  # <-- NEW: Importing the LinearSVC model
from sklearn.metrics import accuracy_score, classification_report

def preprocess_text(text):
    # Download NLTK data (only need to run this once)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()

    # Make lowercase
    text = text.lower()
    # Replace URLs
    text = re.sub(r'http\S+|www\S+', ' _url_ ', text)
    # Replace currency symbols
    text = re.sub(r'[£$€]', ' _currency_ ', text)
    # Replace numbers
    text = re.sub(r'\d+', ' _number_ ', text)
    # Remove punctuation except ! and _
    text = re.sub(r'[^a-z\s_!]', '', text)
    
    # Tokenize
    words = text.split()
    
    # Remove stopwords and lemmatize
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    
    return ' '.join(words)

def train_spam_detector():
    # 1. Load the Dataset
    dataset_url = 'https://raw.githubusercontent.com/mohitgupta-1O1/Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv'
    
    try:
        data = pd.read_csv(dataset_url, encoding='latin-1')
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    # 2. Pre-process the Data
    data = data.drop(columns=['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'], errors='ignore')
    data = data.rename(columns={'v1': 'label', 'v2': 'message'})
    data['label'] = data['label'].map({'ham': 0, 'spam': 1})
    
    print("Cleaning and preprocessing all messages (this may take a moment)...")
    data['cleaned_message'] = data['message'].apply(preprocess_text)
    print("Cleaning complete.")
    
    X = data['cleaned_message']
    y = data['label']
    
    # 3. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Vectorize the Cleaned Text
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    # 5. Train the ML Model
    print("Training the LinearSVC model...")
    # --- THIS IS THE CRITICAL CHANGE ---
    # We use LinearSVC and set class_weight='balanced' to handle the imbalanced data
    model = LinearSVC(class_weight='balanced', max_iter=2000, C=0.5, random_state=42)
    
    model.fit(X_train_tfidf, y_train)
    print("Model training complete.")
    
    # 6. Evaluate the Model
    y_pred = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\n--- Model Evaluation ---")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report (Test Set):")
    # This report will now show a MUCH higher 'recall' for the spam class
    print(classification_report(y_test, y_pred, target_names=['Ham (Not Spam)', 'Spam']))
    
    # 7. Test with new examples
    print("\n--- Testing with new messages ---")
    test_messages = [
        # --- SPAM EXAMPLES ---
        "URGENT: Your mobile number has won $1,500,000! To claim, please visit http://fake-lotto.com and enter code 8821.",
        "Your FedEx package (ID: 823-12) is waiting for you. Please confirm your delivery address: http://fedex-track.me",
        "FREE MONEY! Get $500 in crypto by signing up today! Limited time offer! http://crypto-bonus.net",

        # --- NOT SPAM (HAM) EXAMPLES ---
        "Hey, just confirming our meeting tomorrow at 10 AM. Let me know if that still works for you.",
        "Can you pick up milk on your way home?",
        "Sounds good. See you at the restaurant.",
    ]
    
    # We MUST apply the *same* preprocessing to our test messages
    cleaned_test_messages = [preprocess_text(msg) for msg in test_messages]
    
    test_messages_tfidf = vectorizer.transform(cleaned_test_messages)
    predictions = model.predict(test_messages_tfidf)
    
    print("Model predictions:")
    for msg, pred in zip(test_messages, predictions):
        label = "SPAM" if pred == 1 else "NOT SPAM"
        print(f"  [Prediction: {label}] \t-> Message: '{msg[:70]}...'")

# Run the training function
if __name__ == "__main__":
    train_spam_detector()