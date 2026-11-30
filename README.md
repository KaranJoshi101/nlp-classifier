# Disaster Tweet Intelligence Dashboard

This Streamlit dashboard presents the recorded Natural Language Processing with Disaster Tweets experiments and provides live predictions from the locally saved model artifacts.

## Features

- Overview KPIs and target distribution.
- Interactive validation-metric comparison for four models.
- Live prediction using available saved models.
- Interactive confusion matrices.
- Lightweight training-data explorer.
- Clear separation between validation results and the Kaggle public leaderboard score.
- Graceful handling of missing optional dependencies or model files.

## Setup on Windows

From the project folder in VS Code PowerShell:

```powershell
python -m pip install -r .\requirements-app.txt
streamlit run .\app.py
```

The dashboard opens in a browser. The default local app loads the recorded CSV and model-comparison results without retraining. All locally present trained models remain visible in the model selector; models whose inference dependencies are not installed show an actionable warning instead of being hidden.

### Optional model dependencies

The TF-IDF model works with the baseline environment. The app can use the saved LSTM locally through TensorFlow when available, or through Keras 3 with its PyTorch backend when TensorFlow is unavailable. DistilBERT uses the local PyTorch and Transformers installation:

```powershell
python -m pip install -r .\requirements-app.txt
```

The app loads DistilBERT from `models/distilbert/` with local files only and does not download checkpoints at startup. Set `DISASTER_USE_CUDA=1` before launch only if a CUDA-enabled PyTorch installation and sufficient GPU memory are available. CPU is the default. TensorFlow remains optional because the local Python 3.14 environment may not have a compatible TensorFlow wheel; Keras 3 with its PyTorch backend is used automatically for the saved LSTM artifact.

## Presentation demo

1. Open **Overview** and explain the 7,613 training tweets, 3,263 test tweets, and class balance.
2. Open **Model comparison** and point out that DistilBERT has the best validation F1-score (`0.8217`), while TF-IDF Unigram is much faster.
3. Open **Live prediction**, select an available model, and test a genuine disaster sentence, a figurative use of “disaster,” and an ordinary tweet.
4. Open **Model analysis** and explain false positives versus false negatives using the confusion matrix.
5. Open **Dataset explorer** to search a phrase and show a small sample of the training data.

## Important limitations

- Validation metrics come from the shared stratified 80/20 split, not the Kaggle leaderboard.
- The Kaggle public leaderboard score `0.83236` is shown separately for the submitted DistilBERT predictions.
- TF-IDF timings were measured locally; LSTM and DistilBERT timings were measured in Colab and are not controlled hardware benchmarks.
- A model score is not verified real-world certainty and must not be used as the sole basis for emergency decisions.
- If a model dependency or artifact is missing, that model is disabled rather than replaced with a heuristic.
