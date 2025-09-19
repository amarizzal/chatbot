# chatbot_cli.py
import pickle
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import time
import sys
from colorama import Fore, Style, init

# init colorama
init(autoreset=True)

# --- Load model dan data ---
with open("simcse_model.pkl", "rb") as f:
    model = pickle.load(f)

faq_embeddings = pickle.load(open("simcse_embeddings.pkl", "rb"))
faq = pd.read_pickle("faq_df.pkl")


# --- Fungsi untuk animasi "bot mikir" ---
def thinking_animation():
    for i in range(3):
        sys.stdout.write(".")
        sys.stdout.flush()
        time.sleep(0.4)
    print()


# --- Fungsi untuk mendapat jawaban ---
def get_answer(user_question):
    user_emb = model.encode([user_question])
    similarity = cosine_similarity(user_emb, faq_embeddings)
    idx = similarity.argmax()
    score = similarity[0, idx]

    if score < 0.5:
        return f"{Fore.RED}😕 Maaf, saya belum punya jawaban untuk pertanyaan itu."

    return f"{Fore.BLUE}💡 {faq.iloc[idx]['answer']}"


# --- Main CLI ---
if __name__ == "__main__":
    print(Fore.GREEN + "🤖 Chatbot Pesantren Mahasiswa Al-Hikam (CLI Demo)")
    print(Fore.YELLOW + "Ketik 'exit' untuk keluar.\n")

    while True:
        user_input = input(Fore.GREEN + "Anda: " + Style.RESET_ALL)
        if user_input.lower() in ["exit", "quit", "keluar"]:
            print(Fore.CYAN + "Pesantren: Terima kasih, wassalamu'alaikum 🙏")
            break

        # Bot "berpikir"
        print(Fore.CYAN, end="")
        thinking_animation()

        # Jawaban
        answer = get_answer(user_input)
        print("Pesantren:", answer)
