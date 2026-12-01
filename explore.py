import pandas as pd
df = pd.read_csv("fake_job_postings.csv")

print(df.shape)
print(df.columns)
print(df.head())
print(df['fraudulent'].value_counts())
print(df.isnull().sum())
text_columns = ['title', 'company_profile', 'description', 'requirements', 'benefits']

df[text_columns] = df[text_columns].fillna('')

df['text'] = df['title'] + ' ' + df['company_profile'] + ' ' + df['description'] + ' ' + df['requirements'] + ' ' + df['benefits']

print(df['text'].iloc[0])

import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean_text'] = df['text'].apply(clean_text)

print(df['clean_text'].iloc[0])

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(df['clean_text'])

y = df['fraudulent']

print(X.shape)
print(y.shape)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(X_train.shape)
print(X_test.shape)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000, class_weight='balanced')

model.fit(X_train, y_train)

print("Model trained successfully")

from sklearn.metrics import classification_report, confusion_matrix

y_pred = model.predict(X_test)

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

df[['title', 'clean_text', 'fraudulent']].to_csv('cleaned_preview.csv', index=False)

print("Saved cleaned_preview.csv")

sample_text = "URGENT HIRING Work from home earn 5000 rupees daily no experience needed apply now limited seats send bank details to confirm"

sample_clean = clean_text(sample_text)

sample_vector = vectorizer.transform([sample_clean])

prediction = model.predict(sample_vector)

probability = model.predict_proba(sample_vector)

print("Prediction (0=real, 1=fake):", prediction[0])
print("Probability [real, fake]:", probability[0])

import joblib
joblib.dump(model, 'fake_job_model.pkl')
joblib.dump(vectorizer , 'tfidf_vectorizer.pkl')

print("Model and vectorizer saved successfully")