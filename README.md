# 📰 Fake News Detection using Machine Learning (Logistic Regression)

This project detects **Fake News vs Real News** using Natural Language Processing (NLP) and Machine Learning.
The model is trained on text data using **TF-IDF Vectorization** and **Logistic Regression**, achieving high accuracy on both training and testing datasets.

---

## 🚀 Project Workflow

### **1️⃣ Importing Dependencies**

The project uses:

* NumPy
* Pandas
* Regex (re)
* NLTK (stopwords + stemming)
* TF-IDF Vectorizer
* Logistic Regression
* Train-test split
* Accuracy Score

---

## **2️⃣ Loading the Dataset**

Dataset used:

```
/content/train.csv
```

Operations performed:

* Displaying first 5 rows
* Checking missing values
* Replacing nulls with empty strings
* Combining *author* + *title* into a single `content` column

---

## **3️⃣ Text Preprocessing**

Text cleaning includes:

### ✔ Removing non-alphabet characters

### ✔ Converting to lowercase

### ✔ Tokenizing

### ✔ Removing stopwords

### ✔ Stemming using PorterStemmer

This is applied using a custom function:

```python
def stemming(content):
    ...
```

The cleaned text is stored in the `content` column.

---

## **4️⃣ Feature & Label Separation**

* **X** → Cleaned textual data
* **Y** → Labels (0 = Real, 1 = Fake)

Converted to NumPy arrays.

---

## **5️⃣ Text Vectorization (TF-IDF)**

The TF-IDF Vectorizer converts text into numerical vectors:

```python
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(X)
```

---

## **6️⃣ Train-Test Split**

Data is split with:

```
test_size = 0.2  
stratify = Y  
random_state = 2  
```

---

## **7️⃣ Model Training: Logistic Regression**

```python
model = LogisticRegression()
model.fit(X_train, Y_train)
```

---

## **8️⃣ Model Evaluation**

Two accuracy scores are computed:

### ✔ Training Accuracy

### ✔ Testing Accuracy

Example output:

```
Accuracy score of the training data :  0.987
Accuracy score of the test data :     0.979
```

(Your values may vary slightly.)

---

## **9️⃣ Real Prediction Example**

A single news article is taken from:

```python
X_new = X_test[3]
prediction = model.predict(X_new)
```

Meaning:

* **0 → Real News**
* **1 → Fake News**

The true label from the dataset is also printed for comparison.

---

## 🧠 Technologies Used

| Library      | Purpose                            |
| ------------ | ---------------------------------- |
| NumPy        | Numerical operations               |
| Pandas       | Data handling                      |
| NLTK         | Stopwords + Stemming               |
| Scikit-Learn | TF-IDF, model training, evaluation |

---

## 📁 Project Structure

```
📂 Fake News Detection  
│
├── train.csv                # Dataset  
├── fake_news.ipynb          # Notebook (optional)  
├── model.py                 # Python script (optional)  
├── README.md                # Documentation  
```

---

## 📝 How to Run the Project

### **Install Dependencies**

```bash
pip install numpy pandas nltk scikit-learn
```

Download NLTK stopwords:

```python
import nltk
nltk.download('stopwords')
```

### **Run the Script**

```bash
python model.py
```

Or run in Jupyter/Colab.

---

## 💡 Future Enhancements

* Add news article web scraping
* Deploy model using Flask or Streamlit
* Add advanced models (Naive Bayes, SVM, LSTM, BERT)
* Improve preprocessing with lemmatization

---

## 👨‍💻 Author

An NLP project demonstrating text classification for detecting fake news.
