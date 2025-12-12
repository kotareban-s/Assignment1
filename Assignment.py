import nltk
import re
import spacy
from textblob import TextBlob
from nltk.corpus import stopwords
from collections import Counter
import time
import requests

# Download requirements
nltk.download('punkt')
nltk.download('stopwords')

# Load SpaCy model
nlp = spacy.load("en_core_web_sm")

# Download text
url = "https://corpus.canterbury.ac.nz/descriptions/aliced29.txt"
text = requests.get(url).text

# Clean text
def clean_text(t):
    t = re.sub(r"[\n\t]", " ", t)
    t = re.sub(r"[^a-zA-Z ]", "", t)
    words = t.lower().split()
    sw = set(stopwords.words('english'))
    words = [w for w in words if w not in sw]
    return " ".join(words)

cleaned = clean_text(text)
with open('cleaned.txt', 'w', encoding='utf-8') as f:
    f.write(cleaned)

# Tokenization & frequency
sentences_nltk = nltk.sent_tokenize(text)
words_nltk = nltk.word_tokenize(cleaned)

with open('words.txt', 'w', encoding='utf-8') as f:
    f.write("Sentences:\n")
    for s in sentences_nltk:
        f.write(s + "\n")
    f.write("\nWords:\n")
    for w in words_nltk:
        f.write(w + "\n")

# Top 10 words
freq = Counter(words_nltk).most_common(10)
with open('top10words.txt', 'w', encoding='utf-8') as f:
    for w, c in freq:
        f.write(f"{w}: {c}\n")

# Framework timing
results = []

start = time.time()
_ = nltk.word_tokenize(cleaned)
nltk_time = time.time() - start
results.append(f"NLTK: {nltk_time:.5f}s")

start = time.time()
_ = TextBlob(cleaned).words
textblob_time = time.time() - start
results.append(f"TextBlob: {textblob_time:.5f}s")

start = time.time()
doc = nlp(cleaned)
_ = [token.text for token in doc]
spacy_time = time.time() - start
results.append(f"spaCy: {spacy_time:.5f}s")

with open('time_compares.txt', 'w', encoding='utf-8') as f:
    for r in results:
        f.write(r + "\n")

print("Processing complete. Output files generated.")
