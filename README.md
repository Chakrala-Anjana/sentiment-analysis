# Sentiment Analysis
Classifies reviews as positive or negative.

## Run
```
pip install -r requirements.txt
python sentiment.py
```
On Windows, double-click `run.bat`.

## Steps
1. Download the UCI Sentiment Labelled Sentences dataset (Amazon, IMDb, Yelp; Kotzias et al., 2015).
2. Clean the text (lowercase, remove links, HTML and symbols).
3. Tokenize into words and word pairs, weighted with TF-IDF.
4. Train Logistic Regression on 80% of the data.
5. Evaluate on the other 20% with accuracy and F1.

## Outputs
`results.txt` (metrics) and `confusion_matrix.png`.
