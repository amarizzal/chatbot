# matcher.py
import pickle
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
import re

vectorizer = pickle.load(open('vectorizer.pkl','rb'))
X = pickle.load(open('X_matrix.pkl','rb'))
import pandas as pd
df = pd.read_pickle('faq_df.pkl')

factory = StemmerFactory()
stemmer = factory.create_stemmer()

def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'[^0-9a-z\s]', ' ', text)
    text = ' '.join(text.split())
    return stemmer.stem(text)

def get_best_answer(user_text, top_k=1):
    q = preprocess(user_text)
    v = vectorizer.transform([q])
    sims = cosine_similarity(v, X).flatten()
    idxs = np.argsort(sims)[::-1][:top_k]
    results = [(int(i), float(sims[i]), df.iloc[i]['answer']) for i in idxs]
    return results  # list of (index, score, answer)
