# train_vectorizer_simcse.py
import pandas as pd
import pickle
import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sentence_transformers import SentenceTransformer

# ==============================
# 1. Load dataset FAQ
# ==============================
df = pd.read_csv('faq.csv')  # pastikan ada kolom 'question' dan 'answer'

# ==============================
# 2. Preprocessing
# ==============================
factory = StemmerFactory()
stemmer = factory.create_stemmer()

def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'[^0-9a-z\s]', ' ', text)  # buang karakter non-alfanumerik
    text = ' '.join(text.split())             # rapikan spasi
    text = stemmer.stem(text)                 # stemming bahasa Indonesia
    return text

df['q_proc'] = df['question'].apply(preprocess)

# ==============================
# 3. Load SimCSE model
# ==============================
# Unsupervised SimCSE (umum dipakai untuk semantic similarity)
model = SentenceTransformer('princeton-nlp/sup-simcse-roberta-base')

# ==============================
# 4. Buat embedding
# ==============================
embeddings = model.encode(df['q_proc'].tolist(), show_progress_bar=True)

# ==============================
# 5. Simpan hasil (pickle)
# ==============================
pickle.dump(model, open('simcse_model.pkl','wb'))
pickle.dump(embeddings, open('simcse_embeddings.pkl','wb'))
df.to_pickle('faq_df.pkl')

print("✅ Done: SimCSE embeddings saved.")
