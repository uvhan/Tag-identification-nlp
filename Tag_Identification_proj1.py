import urllib.request
from bs4 import BeautifulSoup
import nltk
import string

from nltk.corpus import stopwords, wordnet
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag, FreqDist

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')

url = "https://en.wikipedia.org/wiki/Tesla,_Inc."
headers = {"User-Agent": "Mozilla/5.0"}

req = urllib.request.Request(url, headers=headers)
html = urllib.request.urlopen(req).read().decode("utf-8")

soup = BeautifulSoup(html, "html.parser")
text = soup.get_text(" ", strip=True).lower()
text = text.translate(str.maketrans("", "", string.punctuation))

tokens = word_tokenize(text)
tokens = [w for w in tokens if w.isalpha()]

stop_words = set(stopwords.words("english"))
tokens = [w for w in tokens if w not in stop_words]

lemmatizer = WordNetLemmatizer()

def wn_pos(tag):
    if tag.startswith('J'): return wordnet.ADJ
    if tag.startswith('V'): return wordnet.VERB
    if tag.startswith('R'): return wordnet.ADV
    return wordnet.NOUN

tokens = [
    lemmatizer.lemmatize(w, wn_pos(t))
    for w, t in pos_tag(tokens)
]

freq = FreqDist(tokens)

for word, count in freq.most_common(20):
    print(word, count)
