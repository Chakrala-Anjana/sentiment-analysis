"""Sentiment analysis: text cleaning, TF-IDF, Logistic Regression."""
import io, re, sys, zipfile, urllib.request
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay

URLS = [
    "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00331/sentiment%20labelled%20sentences.zip",
]
FILES = ["amazon_cells_labelled.txt", "imdb_labelled.txt", "yelp_labelled.txt"]
DATA = Path("data")

def download():
    if all((DATA / f).exists() for f in FILES):
        return
    DATA.mkdir(exist_ok=True)
    for url in URLS:
        try:
            raw = urllib.request.urlopen(url, timeout=60).read()
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                for name in z.namelist():
                    base = name.split("/")[-1]
                    if base in FILES and "__MACOSX" not in name:
                        (DATA / base).write_bytes(z.read(name))
            return
        except Exception as e:
            print("Download failed:", e)
    sys.exit("Could not download the dataset. Check your internet connection.")

def load():
    rows = []
    for f in FILES:
        for line in (DATA / f).read_text(encoding="utf-8").split("\n"):
            if "\t" in line:
                text, label = line.rsplit("\t", 1)
                rows.append((text.strip(), int(label), f.split("_")[0]))
    return pd.DataFrame(rows, columns=["text", "label", "source"])

def clean(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|<.*?>", " ", text)
    text = re.sub(r"n't\b", " not", text)
    return re.sub(r"[^a-z\s]", " ", text)

download()
df = load().drop_duplicates(subset=["text", "label"])
print("Sentences:", len(df))
print(df.label.value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    df.text, df.label, test_size=0.2, stratify=df.label, random_state=42)
# Stop words are kept because words like "not" change the sentiment
model = make_pipeline(TfidfVectorizer(preprocessor=clean, ngram_range=(1, 2)),
                      LogisticRegression(C=5, max_iter=1000))
model.fit(X_train, y_train)
pred = model.predict(X_test)

report = (f"Accuracy: {accuracy_score(y_test, pred):.4f}\n"
          f"F1 score: {f1_score(y_test, pred):.4f}\n\n"
          + classification_report(y_test, pred, target_names=["negative", "positive"]))
print(report)
Path("results.txt").write_text(report)
ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["negative", "positive"])
plt.savefig("confusion_matrix.png", bbox_inches="tight")

for s in ["I love this phone, it works great", "The food was not good", "Worst movie ever"]:
    print(s, "->", "positive" if model.predict([s])[0] else "negative")

if "--no-input" not in sys.argv:
    while True:
        s = input("\nType a review (Enter to quit): ").strip()
        if not s:
            break
        print("positive" if model.predict([s])[0] else "negative")
