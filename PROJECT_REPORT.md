# Disaster Tweet Classifier: Project Report

**Last updated:** 2026-10-24  
**Current implementation status:** Complete consolidated notebook workflow with verified traditional ML, LSTM, and DistilBERT experiments and locally retained artifacts.

## 1. Report Scope

This report documents the work completed so far for the Natural Language Processing with Disaster Tweets project, including the consolidated executable notebook and its verified local execution.

The completed work covers:

- Workspace and dataset inspection.
- Project structure creation.
- Dataset loading and schema validation.
- Reusable tweet preprocessing utilities.
- Initial exploratory data analysis utilities.
- Generation of initial EDA figures.
- Basic automated tests.
- Baseline dependency configuration.
- A portable, single-notebook implementation of the complete workflow.
- A verified TF-IDF/Logistic Regression baseline.
- Submission-generation and interactive prediction utilities.
- Colab upload guidance and optional dependency setup instructions.
- Hardened LSTM and DistilBERT training sections with shared validation data.
- Cross-model error-analysis output for every model that completes evaluation.
- Completed LSTM training and validation in a Colab TensorFlow runtime.
- Completed DistilBERT fine-tuning and validation in a Colab CUDA runtime.
- Updated the model comparison with actual deep-learning metrics and timings.
- Downloaded the trained LSTM, tokenizer, DistilBERT checkpoint, tokenizer files, and generated figures into the local project.
- Added a Streamlit dashboard with interactive comparison charts, live model inference, confusion-matrix analysis, and a dataset explorer.
- Enabled local inference for all three saved model families: TF-IDF, LSTM through Keras 3's PyTorch backend when TensorFlow is unavailable, and DistilBERT through local PyTorch/Transformers.

The experiments were trained in Colab and their outputs are now retained locally. The local Windows/Python 3.14 environment still lacks TensorFlow and Transformers and has CPU-only PyTorch, so local retraining remains unavailable without a compatible environment.

## 2. Project Objective

The project will classify tweets into two categories:

- `1`: The tweet refers to a real disaster.
- `0`: The tweet does not refer to a real disaster.

The planned project will compare:

1. Traditional machine learning using TF-IDF and Logistic Regression.
2. A small TensorFlow/Keras LSTM model.
3. A DistilBERT classifier fine-tuned with PyTorch and Hugging Face Transformers.

All models are intended to use the same held-out validation split for a fair comparison.

## 3. Workspace Inspection

At the beginning of the work, the workspace contained:

```text
nlp_project/
├── code.ipynb
├── disaster_tweets_nlp.ipynb
├── app.py
├── README.md
├── requirements-app.txt
└── nlp-getting-started/
    ├── train.csv
    ├── test.csv
    └── sample_submission.csv
```

The notebook [code.ipynb](./code.ipynb) was empty and was not modified.

The Kaggle dataset was already available locally, so no automatic download mechanism was added.

## 4. Dataset Inspection Results

The provided files were loaded successfully.

| File | Rows | Columns |
|---|---:|---:|
| `train.csv` | 7,613 | 5 |
| `test.csv` | 3,263 | 4 |
| `sample_submission.csv` | 3,263 | 2 |

### 4.1 Training columns

The training data contains:

- `id`
- `keyword`
- `location`
- `text`
- `target`

The target column is binary and contains the expected disaster classification labels.

### 4.2 Test columns

The test data contains:

- `id`
- `keyword`
- `location`
- `text`

As expected, the test data does not contain labels.

### 4.3 Sample submission columns

The sample submission contains:

- `id`
- `target`

This format is used by the notebook's submission-generation and validation functions.

### 4.4 Missing values

Missing-value counts in the training data:

| Column | Missing values |
|---|---:|
| `id` | 0 |
| `keyword` | 61 |
| `location` | 2,533 |
| `text` | 0 |
| `target` | 0 |

The implementation does not assume that optional metadata fields are complete.

### 4.5 Duplicate rows

The training data contained:

```text
Duplicate rows: 0
```

## 5. Target Distribution

The target distribution was calculated from the training data.

| Target | Meaning | Count | Percentage |
|---:|---|---:|---:|
| 0 | Not a real disaster | 4,342 | 57.03% |
| 1 | Real disaster | 3,271 | 42.97% |

The classes are moderately imbalanced, so later model evaluation should report precision, recall, and F1-score in addition to accuracy.

The target distribution plot was saved to:

- [reports/figures/target_distribution.png](./reports/figures/target_distribution.png)

## 6. Implemented Project Structure

The current project structure is:

```text
nlp_project/
├── .gitignore
├── code.ipynb
├── requirements.txt
├── PROJECT_REPORT.md
├── disaster_tweets_nlp.ipynb
├── data/
│   └── raw/
│       └── .gitkeep
├── models/
│   ├── best_tfidf_logistic_regression.joblib
│   ├── lstm.keras
│   ├── lstm_tokenizer.json
│   └── distilbert/
│       ├── config.json
│       ├── model.safetensors
│       ├── tokenizer.json
│       └── tokenizer_config.json
├── nlp-getting-started/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── reports/
│   └── figures/
│       ├── eda_overview.png
│       ├── metadata_frequency.png
│       ├── lstm_training_history.png
│       ├── model_f1_comparison.png
│       ├── target_distribution.png
│       └── tweet_length_by_class.png
├── scripts/
│   ├── __init__.py
│   └── run_eda.py
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   └── preprocessing.py
├── tests/
│   ├── test_data_loader.py
│   └── test_preprocessing.py
```

The primary consolidated deliverable is [disaster_tweets_nlp.ipynb](./disaster_tweets_nlp.ipynb). It does not import from `src/` or `scripts/`, so it can be uploaded by itself to Google Colab after the three CSV files are provided.

The trained deep-learning artifacts have now been downloaded from Colab into [models/](./models/). The DistilBERT directory contains the configuration, safetensors weights, and tokenizer files required for loading the saved checkpoint.

The presentation dashboard is implemented in [app.py](./app.py), with application-specific dependencies listed in [requirements-app.txt](./requirements-app.txt) and usage instructions in [README.md](./README.md).

## 7. Implemented Components

### 7.1 Dataset loading

[src/data_loader.py](./src/data_loader.py) provides:

- `DatasetPaths`
- `load_train_data`
- `load_test_data`
- `load_sample_submission`
- `load_dataset`

The loader:

- Checks that files exist.
- Produces clear errors when files are missing.
- Reads CSV files with pandas.
- Validates required columns.
- Loads all three competition files in a consistent order.

Required columns are explicitly checked:

```text
Training: id, keyword, location, text, target
Test:     id, keyword, location, text
Sample:   id, target
```

### 7.2 Text preprocessing

[src/preprocessing.py](./src/preprocessing.py) provides:

- `preprocess_text`
- `preprocess_series`

The current preprocessing behavior:

- Safely handles `None` and missing numeric values.
- Normalizes whitespace.
- Replaces URLs with the stable token `URL`.
- Replaces user mentions with the stable token `USER`.
- Removes the hashtag marker while retaining the hashtag word.
- Preserves meaningful punctuation and negation.
- Supports an optional `extensive=True` mode.

The extensive mode:

- Converts text to lowercase.
- Limits excessive repeated punctuation.

The default mode is intentionally conservative to avoid removing potentially useful information such as punctuation, hashtags, emojis, and negation cues.

### 7.3 EDA utilities

[src/eda.py](./src/eda.py) provides:

- `add_text_features`
- `class_summary`
- `most_frequent_ngrams`
- `save_eda_figures`

The text features currently include:

- Character length.
- Word count.

The n-gram helper supports:

- Unigrams.
- Bigrams.
- Configurable top-N output.

The helper was validated using real disaster tweets from the training data.

### 7.4 EDA command-line script

[scripts/run_eda.py](./scripts/run_eda.py) loads the dataset, prints basic summaries, and saves the initial figures.

Command used:

```powershell
python -m scripts.run_eda `
  --data-dir .\nlp-getting-started `
  --output-dir .\reports\figures
```

The script reported:

```text
Train shape: (7613, 5)
Test shape: (3263, 4)
Sample submission shape: (3263, 2)
```

### 7.5 Consolidated notebook

The notebook contains 32 ordered Markdown and code cells covering:

- Configuration for local VS Code or Google Colab.
- Conditional optional dependency and GPU detection.
- Dataset loading and schema validation.
- Inline EDA and saved figures.
- Self-contained preprocessing and n-gram analysis.
- One shared stratified train-validation split.
- Evaluation and error-analysis helpers.
- TF-IDF unigram and unigram-plus-bigram Logistic Regression experiments.
- Optional TensorFlow/Keras LSTM training.
- Optional PyTorch/Hugging Face DistilBERT fine-tuning with per-epoch F1 selection, early stopping, and CPU/GPU handling.
- Model comparison.
- Cross-model false-positive and false-negative analysis.
- Kaggle submission creation and validation.
- Interactive custom-tweet prediction.
- Conclusions and responsible-use guidance.

The notebook keeps the traditional pipeline serializable by preprocessing the text before passing it to a pipeline containing only `TfidfVectorizer` and `LogisticRegression`. This avoids notebook-local callable serialization problems with joblib.

Deep-learning execution is controlled independently with `RUN_LSTM` and `RUN_DISTILBERT`. The notebook does not install packages or download a pretrained checkpoint unless the relevant flag is explicitly enabled.

### 7.6 Streamlit dashboard

The dashboard provides:

- Overview KPIs for dataset size, evaluated models, best validation F1, and the separate Kaggle public leaderboard score.
- Interactive Plotly metric and timing charts sourced from `reports/model_comparison.csv`.
- Lazy live inference using the saved TF-IDF model and optional LSTM/DistilBERT artifacts.
- Visibility of every locally present trained artifact, with actionable dependency warnings when optional inference packages are unavailable.
- Interactive validation confusion matrices.
- A lightweight training-data explorer with target filtering and text search.

The app does not retrain models or download checkpoints at startup. DistilBERT uses the local checkpoint under `models/distilbert/`; CUDA is opt-in through `DISASTER_USE_CUDA=1`, while CPU is the default. The LSTM loader uses TensorFlow when available and falls back to Keras 3 with the PyTorch backend, allowing the saved `.keras` artifact to run in the current Python 3.14 environment.

## 8. Generated EDA Figures

The executed notebook generated the following figures in `reports/figures/`:

- [reports/figures/eda_overview.png](./reports/figures/eda_overview.png): target distribution, character length, and word-count distributions.
- [reports/figures/metadata_frequency.png](./reports/figures/metadata_frequency.png): frequent keyword and location values.
- [reports/figures/model_f1_comparison.png](./reports/figures/model_f1_comparison.png): validation F1-score comparison for all four evaluated models.
- [reports/figures/lstm_training_history.png](./reports/figures/lstm_training_history.png): LSTM training and validation loss and accuracy.

### 8.1 Target distribution

File:

- [reports/figures/target_distribution.png](./reports/figures/target_distribution.png)

This figure visualizes the number of tweets in each target class.

### 8.2 Tweet length by class

File:

- [reports/figures/tweet_length_by_class.png](./reports/figures/tweet_length_by_class.png)

This figure compares tweet character-length distributions for the two target classes.

The original command-line EDA also generated the target distribution and tweet-length figures listed above. The notebook additionally combines related plots into the overview and metadata figures.

## 9. Dependencies

The baseline dependencies are declared in [requirements.txt](./requirements.txt):

- pandas
- NumPy
- scikit-learn
- Matplotlib
- Seaborn
- joblib
- pytest

The optional deep-learning and application dependencies are documented but commented out:

- TensorFlow
- PyTorch
- Hugging Face Transformers
- datasets
- Streamlit

This keeps the initial environment lightweight while allowing the later stages to install deep-learning dependencies only when needed.

## 10. Automated Tests

Tests are located in:

- [tests/test_preprocessing.py](./tests/test_preprocessing.py)
- [tests/test_data_loader.py](./tests/test_data_loader.py)

The tests cover:

- Missing-value handling.
- Preservation of negation.
- URL replacement.
- Mention replacement.
- Hashtag-word retention.
- Pandas index preservation.
- Missing dataset file errors.
- Missing required-column errors.

Validation command:

```powershell
python -m pytest -q
```

Result:

```text
5 passed
```

Python syntax compilation also passed for the source, scripts, and tests.

### 10.1 Notebook validation

The consolidated notebook was validated as follows:

- JSON structure parsed successfully.
- Notebook format is `nbformat` 4.
- All 14 code cells parsed successfully with Python's AST parser before the executed Colab run.
- The baseline path executed successfully locally.
- The supplied executed notebook output confirms that both deep-learning sections completed in Colab.
- The local dataset was loaded successfully.
- EDA, preprocessing, splitting, model training, evaluation, and error analysis completed.
- A validated 3,263-row submission was generated and then removed as a temporary validation file.
- Custom-tweet prediction completed successfully.
- The notebook contains no imports from `src/` or `scripts/`.
- The existing project test suite still passes after the notebook changes.
- The Colab upload helper and optional dependency setup cells are present and guarded so local execution does not require `google.colab`.
- The baseline was re-executed after the deep-learning section changes with `RUN_LSTM=False` and `RUN_DISTILBERT=False`.
- Cross-model error-analysis code executed for every trained model.
- The LSTM ran for four epochs before early stopping restored the best validation weights.
- DistilBERT ran for two epochs and selected the first epoch by validation F1-score because the second epoch did not improve.

## 11. Verified model results

The notebook used a fixed random seed of `42` and a stratified 80/20 split:

- Training examples: `6,090`
- Validation examples: `1,523`

The validation metrics below were generated by the executed notebook on the same validation examples:

| Model | Accuracy | Precision | Recall | F1-score | Training time (s) | Inference time (s) |
|---|---:|---:|---:|---:|---:|---:|
| DistilBERT | 0.8536 | 0.8610 | 0.7859 | 0.8217 | 98.99 | 3.03 |
| TF-IDF unigram | 0.8234 | 0.8235 | 0.7492 | 0.7846 | 0.12 | 0.04 |
| TF-IDF unigram + bigram | 0.8168 | 0.8238 | 0.7294 | 0.7737 | 0.42 | 0.11 |
| LSTM | 0.7997 | 0.7632 | 0.7737 | 0.7684 | 122.49 | 3.13 |

The unigram model was selected as the best traditional model by validation F1-score and saved as:

- `models/best_tfidf_logistic_regression.joblib`

The executed baseline also produced:

- Classification reports.
- Confusion matrices.
- False-positive examples.
- False-negative examples.
- Training and inference timing values.
- `reports/model_comparison.csv`.
- `reports/figures/model_f1_comparison.png`.

These values are actual results from the local traditional-ML run and the supplied executed Colab run, not placeholders.

The current comparison file contains all four models from the completed run. The highest validation F1-score was achieved by DistilBERT (`0.8217`), followed by TF-IDF unigram (`0.7846`), TF-IDF unigram plus bigram (`0.7737`), and LSTM (`0.7684`).

The updated notebook populates the comparison table only from `results` records created after successful evaluation. If an optional model is skipped in a future run, its row will be absent rather than assigned fabricated values.

The final local [reports/model_comparison.csv](./reports/model_comparison.csv) contains four evaluated model rows plus the CSV header. Its values match the metrics documented above.

### 11.1 Confusion matrices

The completed run produced these validation confusion matrices:

| Model | True negatives | False positives | False negatives | True positives |
|---|---:|---:|---:|---:|
| TF-IDF unigram | 764 | 105 | 164 | 490 |
| TF-IDF unigram + bigram | 767 | 102 | 177 | 477 |
| LSTM | 712 | 157 | 148 | 506 |
| DistilBERT | 786 | 83 | 140 | 514 |

DistilBERT had the fewest false positives and false negatives in this run. The LSTM identified slightly more real-disaster tweets than the traditional models, but at the cost of substantially more false positives.

### 11.2 Error analysis

The executed notebook displayed false-positive and false-negative examples for all four models. Common observed error patterns included:

- False positives caused by disaster-related words used in political, figurative, entertainment, or general discussion contexts.
- False negatives involving figurative language, ambiguous event descriptions, unusual formatting, or tweets whose disaster meaning depends on context not represented by individual words.
- Negation and idiomatic phrases remained difficult for the simpler models.

These are evidence-based patterns from displayed examples, not claims about hidden model reasoning.

### 11.3 Performance trade-offs

DistilBERT achieved the strongest validation F1-score, improving on the TF-IDF unigram baseline by approximately `0.0371`. It required about 99 seconds of training and 3.03 seconds for validation inference in the Colab T4 run.

The TF-IDF models trained in well under one second locally and had much lower inference time. The LSTM required about 122 seconds in the Colab TensorFlow run and produced the lowest F1-score of the four evaluated models. These timings are environment-specific and should not be treated as hardware-independent benchmarks.

## 12. Files Excluded from Version Control

[.gitignore](./.gitignore) excludes:

- Python cache files.
- Test caches.
- Virtual environments.
- Jupyter checkpoints.
- Raw dataset contents.
- Model artifacts.
- Generated reports.
- Kaggle submission files.

This prevents datasets, trained weights, generated artifacts, and local environments from being committed accidentally.

## 13. Environment Notes

The baseline dependencies were installed successfully for the current Python environment.

The local environment facts are:

| Component | Observed state |
|---|---|
| Python | 3.14.3 |
| TensorFlow | Not installed |
| PyTorch | 2.13.0+cpu |
| CUDA | Unavailable |
| Transformers | Not installed |

The local notebook run therefore skipped the deep-learning sections. The supplied completed run used a Colab-style Linux environment with Python `3.13.16`, TensorFlow `2.21.0`, PyTorch `2.11.0+cu130`, Transformers `5.20.2`, and a Tesla T4 CUDA device.

The Colab LSTM run completed successfully. The Colab DistilBERT run loaded `distilbert-base-uncased`, fine-tuned it for the configured epochs, selected the best validation-F1 checkpoint, and completed evaluation.

The notebook includes explicit, separate setup instructions:

```python
# LSTM
%pip install -q tensorflow

# DistilBERT
%pip install -q torch transformers
```

These commands are intentionally not executed automatically.

## 14. Work Not Yet Completed

The following planned stages remain:

1. Optionally add model-artifact loading tests for the Keras and Hugging Face outputs.
2. Rerun the full notebook locally only if compatible deep-learning packages become available.

The notebook intentionally does not include Streamlit because the requested final interface is the notebook's interactive prediction section.

No Kaggle submission has been retained as a project output. Submission generation was executed against a temporary validation path, checked for schema, row count, ID ordering, integer dtype, and binary targets, and then removed.

The traditional Logistic Regression, LSTM, and DistilBERT models were all trained and evaluated successfully in their respective verified environments. The local workspace now retains the traditional joblib artifact, the Keras LSTM model and tokenizer, and the DistilBERT checkpoint and tokenizer files downloaded from Colab.

The core project deliverables are complete. The two items above are optional maintenance or reproducibility improvements, not blockers for the completed project workflow.

## 15. Reproducibility Commands

### Install baseline dependencies

```powershell
python -m pip install -r .\requirements.txt
```

### Run the tests

```powershell
python -m pytest -q
```

### Run the initial EDA

```powershell
python -m scripts.run_eda `
  --data-dir .\nlp-getting-started `
  --output-dir .\reports\figures
```

### Run the consolidated notebook

Open [disaster_tweets_nlp.ipynb](./disaster_tweets_nlp.ipynb) in Jupyter or VS Code and execute cells from top to bottom. Keep `RUN_LSTM=False` and `RUN_DISTILBERT=False` for the lightweight baseline. Set either flag to `True` only after installing its optional dependencies.

### Run the dashboard

```powershell
python -m pip install -r .\requirements-app.txt
streamlit run .\app.py
```

The dashboard smoke test was completed locally using Streamlit's health endpoint. All three saved model families were also exercised with a real sample tweet: TF-IDF, LSTM through Keras 3's PyTorch backend, and DistilBERT through local Transformers/PyTorch inference.

## 16. Final Summary

The project is complete for the requested notebook-based workflow and now includes a presentation-ready dashboard. The local Kaggle data was validated, reusable data and preprocessing logic was incorporated into the portable notebook, EDA outputs and trained-model figures were downloaded, the traditional baseline was executed and preserved, submission generation was validated, all three model families were evaluated on the same held-out validation split, the Streamlit app passed a startup health check, and five automated tests pass.

The deep-learning experiments and artifact transfer are complete and documented with actual metrics. DistilBERT achieved the best validation F1-score (`0.8217`), while TF-IDF unigram provided the strongest lightweight baseline (`0.7846`) at a fraction of the training and inference cost. Future work is limited to optional artifact-loading tests, local inference setup if compatible packages are installed, and additional experiments that preserve the documented validation protocol.
