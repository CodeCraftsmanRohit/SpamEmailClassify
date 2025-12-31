

```md
# 📧 Email / SMS Spam Classifier using NLP & Machine Learning

An end-to-end Natural Language Processing (NLP) project that classifies messages as **Spam** or **Ham (Not Spam)** using classical machine learning techniques like **TF-IDF** and **Naive Bayes**.

---

## 🚀 Project Overview

Spam messages often contain repetitive promotional words such as *free*, *win*, *call*, etc.
This project builds a machine learning pipeline that learns these patterns and predicts whether a given message is spam or not.

The model is trained on a labeled dataset and achieves **high precision**, which is critical for spam detection to avoid misclassifying legitimate messages.

---

## 🧠 How It Works (High Level)

```

Raw Text Message
↓
Text Preprocessing
(lowercase, tokenize, remove stopwords, stemming)
↓
TF-IDF Vectorization
(text → numerical features)
↓
Naive Bayes Classifier
↓
Spam / Ham Prediction

```

---

## 📂 Dataset

- **Source**: SMS Spam Collection Dataset
- **Total Messages**: ~5,000+
- **Classes**:
  - `0` → Ham (Not Spam)
  - `1` → Spam
- Dataset is **imbalanced** (more ham than spam)

---

## 🧹 Data Cleaning & Preprocessing

### Steps Performed:
- Removed unnecessary columns
- Renamed columns for clarity
- Removed duplicate messages
- Label encoded target variable
- Text preprocessing:
  - Lowercasing
  - Tokenization
  - Stopword removal
  - Punctuation removal
  - Stemming (Porter Stemmer)

Example:
```

"I'm gonna win prizes today!"
→ "gonna win prize today"

````

---

## 🔢 Feature Engineering

### 1. Length-Based Features (EDA)
- Number of characters
- Number of words
- Number of sentences

### 2. TF-IDF Vectorization
- Converts text into numerical vectors
- Assigns higher weight to important and rare words
- `max_features = 3000`

---

## 🤖 Model Building

Multiple machine learning models were tested, including:
- Naive Bayes (Gaussian, Multinomial, Bernoulli)
- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest
- Gradient Boosting
- XGBoost
- Ensemble Models (Voting Classifier)

### ✅ Best Performing Model:
- **Multinomial Naive Bayes**
- Chosen for its strong performance on text data and probabilistic nature

---

## 📊 Evaluation Metrics

Instead of relying only on accuracy, **precision** was prioritized.

- **Accuracy**: Overall correctness
- **Precision**: Correct spam predictions / All spam predictions

📌 Precision is critical because marking a valid message as spam is costly.

---

## 🧪 Example Predictions

```python
predict_message("Ok bro, I will call you in the evening")
# Output: HAM ✅

predict_message("Congratulations! You have won a free prize. Call now")
# Output: SPAM 🚨
````

---

## 💾 Model Saving

The trained model and vectorizer are saved using `pickle` for deployment:

```python
pickle.dump(tfidf, open('vectorizer.pkl', 'wb'))
pickle.dump(mnb, open('model.pkl', 'wb'))
```

These files can be reused in a web app or API.

---

## 🛠️ Tech Stack

* Python
* Pandas, NumPy
* NLTK
* Scikit-learn
* Seaborn & Matplotlib
* Pickle

---

## 📌 Key Learnings

* Importance of text preprocessing in NLP
* Why TF-IDF works well for spam detection
* Why Naive Bayes is effective for text classification
* Handling imbalanced datasets
* Evaluating models using the right metrics
* Building an end-to-end ML pipeline

---

## 📈 Future Improvements

* Train on an email-specific spam dataset
* Add confidence/probability scores
* Deploy as a Streamlit or Flask web application
* Use lemmatization instead of stemming
* Experiment with deep learning models (LSTM / BERT)

---

## 👨‍💻 Author

**Rohit Kumar**
B.Tech | Machine Learning & NLP Enthusiast
