<h1 align="center">💬 Sentiment Analysis on Product Reviews</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
</p>

A machine learning app that analyses product reviews and predicts the customer's sentiment (positive, negative or neutral) using NLP techniques.

## 🎯 Problem Statement
Reading thousands of product reviews by hand takes a lot of time. This project classifies reviews automatically, so businesses can quickly understand customer opinions.

## ⚙️ How It Works
1. The user enters a product review.
2. **TF-IDF Vectorizer** converts the text into numbers.
3. A **Logistic Regression** model predicts the sentiment.
4. The result is shown in the Streamlit app.

## 📁 Project Structure
| File | Description |
|---|---|
| `app.py` | Streamlit web app |
| `sentiment_model.pkl` | Trained classification model |
| `tfidf_vectorizer.pkl` | Fitted TF-IDF vectorizer |

## ▶️ Run Locally
```bash
git clone https://github.com/ankurpatel525/ML-Preject.git
cd ML-Preject
pip install streamlit scikit-learn
streamlit run app.py
```

## 🚀 Future Improvements
- Deploy the app online
- Add the training notebook and dataset details
- Try deep learning models and compare results

## 👤 Author
**Ankur Kumar Patel**
[GitHub](https://github.com/ankurpatel525) · [Email](mailto:ankurkumarpatel525@gmail.com)
