# Disaster Tweet Classification

Classifies tweets as real disasters or not, using the Kaggle [Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started) dataset. Four models are compared, and a Streamlit dashboard runs live predictions.

## Results

Validation set: stratified 80/20 split.

| Model | Accuracy | F1 |
|---|---|---|
| DistilBERT | 0.854 | **0.822** |
| TF-IDF (unigram) | 0.823 | 0.785 |
| TF-IDF (unigram + bigram) | 0.817 | 0.774 |
| LSTM | 0.800 | 0.768 |

Kaggle public leaderboard (DistilBERT): **0.83236**

## Project structure

```
app.py                      Streamlit dashboard
disaster_tweets_nlp.ipynb   Training and evaluation notebook
src/                        Data loading, preprocessing, EDA
scripts/run_eda.py          Generates EDA figures
tests/                      Unit tests
nlp-getting-started/        Kaggle dataset
reports/                    Model comparison results
PROJECT_REPORT.md           Full project report
```

## Usage

```powershell
pip install -r requirements.txt       # analysis and tests
pip install -r requirements-app.txt   # dashboard
streamlit run app.py
pytest
```

Trained models aren't stored in the repository. Run the notebook to create them in `models/`. The dashboard turns off any model whose files are missing.

## Limitations

Model scores are not real-world certainty. Don't use them as the only basis for emergency decisions.
