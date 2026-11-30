"""Streamlit dashboard for the Disaster Tweets NLP project."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:  # pragma: no cover - dependency is declared in requirements-app.txt
    px = None
    go = None
    make_subplots = None

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DATA_DIR = ROOT / "nlp-getting-started"
COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"

RECORDED_RESULTS = pd.DataFrame(
    [
        ["DistilBERT", 0.8535784635587655, 0.8609715242881072, 0.7859327217125383, 0.8217426059152678, 98.99491075600008, 3.025045367000075],
        ["TF-IDF Unigram", 0.8233749179251477, 0.8235294117647058, 0.7492354740061162, 0.7846277021617294, 0.11857223300012265, 0.03755105300024297],
        ["TF-IDF Unigram + Bigram", 0.8168089297439265, 0.8238341968911918, 0.7293577981651376, 0.7737226277372263, 0.42331993000016155, 0.10505339100018318],
        ["LSTM", 0.7997373604727511, 0.7631975867269984, 0.7737003058103975, 0.768413059984814, 122.48761763599987, 3.1348595640001804],
    ],
    columns=["model", "accuracy", "precision", "recall", "f1", "training_time_seconds", "inference_time_seconds"],
)

MODEL_ALIASES = {
    "DistilBERT": "distilbert",
    "TF-IDF Unigram": "tfidf_unigram",
    "TF-IDF Unigram + Bigram": "tfidf_unigram_bigram",
    "LSTM": "lstm",
}
CONFUSION_MATRICES = {
    "TF-IDF Unigram": [[764, 105], [164, 490]],
    "TF-IDF Unigram + Bigram": [[767, 102], [177, 477]],
    "LSTM": [[712, 157], [148, 506]],
    "DistilBERT": [[786, 83], [140, 514]],
}
URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
MENTION_RE = re.compile(r"(?<!\w)@\w+")
WHITESPACE_RE = re.compile(r"\s+")
REPEATED_PUNCTUATION_RE = re.compile(r"([!?.,])\1{2,}")


def preprocess_text(text: object, extensive: bool = False) -> str:
    """Match the notebook's preprocessing used before TF-IDF inference."""

    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    value = URL_RE.sub(" URL ", str(text))
    value = MENTION_RE.sub(" USER ", value).replace("#", "")
    value = WHITESPACE_RE.sub(" ", value).strip()
    if extensive:
        value = REPEATED_PUNCTUATION_RE.sub(r"\1\1", value.lower())
    return value


def model_artifact_status() -> dict[str, tuple[bool, str]]:
    """Return availability without loading large model files."""

    return {
        "TF-IDF Unigram": (
            (MODELS_DIR / "best_tfidf_logistic_regression.joblib").is_file(),
            "models/best_tfidf_logistic_regression.joblib",
        ),
        "LSTM": (
            (MODELS_DIR / "lstm.keras").is_file() and (MODELS_DIR / "lstm_tokenizer.json").is_file(),
            "models/lstm.keras and models/lstm_tokenizer.json",
        ),
        "DistilBERT": (
            (MODELS_DIR / "distilbert" / "config.json").is_file()
            and (MODELS_DIR / "distilbert" / "model.safetensors").is_file()
            and (MODELS_DIR / "distilbert" / "tokenizer.json").is_file(),
            "models/distilbert/",
        ),
    }


@st.cache_data
def load_comparison() -> pd.DataFrame:
    """Load recorded metrics, validating the CSV before using it."""

    required = set(RECORDED_RESULTS.columns)
    if not COMPARISON_PATH.is_file():
        return RECORDED_RESULTS.copy()
    try:
        data = pd.read_csv(COMPARISON_PATH)
        if not required.issubset(data.columns):
            return RECORDED_RESULTS.copy()
        data = data.copy()
        data["model"] = data["model"].replace(
            {"distilbert": "DistilBERT", "tfidf_unigram": "TF-IDF Unigram",
             "tfidf_unigram_bigram": "TF-IDF Unigram + Bigram", "lstm": "LSTM"}
        )
        data = data[data["model"].isin(MODEL_ALIASES)].copy()
        ordered_columns = [
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "training_time_seconds",
            "inference_time_seconds",
        ]
        return data[ordered_columns].sort_values("f1", ascending=False)
    except (OSError, pd.errors.ParserError, ValueError):
        return RECORDED_RESULTS.copy()


@st.cache_data
def load_train_data() -> pd.DataFrame | None:
    path = DATA_DIR / "train.csv"
    if not path.is_file():
        return None
    try:
        data = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        return None
    required = {"text", "target"}
    return data if required.issubset(data.columns) else None


@st.cache_resource
def load_tfidf_model() -> Any:
    return joblib.load(MODELS_DIR / "best_tfidf_logistic_regression.joblib")


@st.cache_resource
def load_lstm_model() -> tuple[Any, Any]:
    """Load the Keras artifact using TensorFlow, or Keras 3's torch backend."""

    tokenizer_config = json.loads(
        (MODELS_DIR / "lstm_tokenizer.json").read_text(encoding="utf-8")
    )["config"]
    try:
        import tensorflow as tf

        model = tf.keras.models.load_model(MODELS_DIR / "lstm.keras", compile=False)
        from tensorflow.keras.preprocessing.sequence import pad_sequences
    except ImportError:
        os.environ.setdefault("KERAS_BACKEND", "torch")
        import keras

        model = keras.models.load_model(MODELS_DIR / "lstm.keras", compile=False)
        pad_sequences = keras.utils.pad_sequences
    return model, tokenizer_config, pad_sequences


def lstm_sequence(text: str, tokenizer_config: dict[str, Any], pad_sequences: Any) -> Any:
    """Recreate the saved Keras Tokenizer's word-index sequence for inference."""

    value = text.lower() if tokenizer_config.get("lower", True) else text
    filters = tokenizer_config.get("filters", "")
    value = value.translate(str.maketrans({character: " " for character in filters}))
    tokens = value.split(tokenizer_config.get("split", " "))
    word_index = json.loads(tokenizer_config["word_index"])
    oov_token = tokenizer_config.get("oov_token")
    oov_index = word_index.get(oov_token) if oov_token else None
    sequence = [word_index.get(token, oov_index) for token in tokens if token]
    sequence = [token for token in sequence if token is not None]
    return pad_sequences([sequence], maxlen=80)


@st.cache_resource
def load_distilbert_model() -> tuple[Any, Any, str]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    use_cuda = os.environ.get("DISASTER_USE_CUDA", "").lower() in {"1", "true", "yes"}
    device = "cuda" if use_cuda and torch.cuda.is_available() else "cpu"
    checkpoint = MODELS_DIR / "distilbert"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device)
    model.eval()
    return model, tokenizer, device


def available_models() -> dict[str, str]:
    status = model_artifact_status()
    available: dict[str, str] = {}
    if status["TF-IDF Unigram"][0]:
        available["TF-IDF Unigram"] = "Trained artifact available"
    if status["LSTM"][0]:
        try:
            try:
                import tensorflow  # noqa: F401
                backend = "TensorFlow"
            except ImportError:
                os.environ.setdefault("KERAS_BACKEND", "torch")
                import keras  # noqa: F401
                backend = "Keras 3 torch backend"
            available["LSTM"] = f"Trained artifact and {backend} available"
        except ImportError:
            available["LSTM"] = "Trained artifact available; install TensorFlow or Keras for inference"
    if status["DistilBERT"][0]:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            available["DistilBERT"] = "Trained artifact and inference dependencies available"
        except ImportError:
            available["DistilBERT"] = "Trained artifact available; install torch and transformers for inference"
    return available


def predict_with_model(model_name: str, text: str) -> tuple[int, float | None]:
    """Run real inference and return binary prediction plus positive score."""

    alias = MODEL_ALIASES[model_name]
    if alias == "tfidf_unigram":
        model = load_tfidf_model()
        cleaned = [preprocess_text(text, extensive=True)]
        return int(model.predict(cleaned)[0]), float(model.predict_proba(cleaned)[0, 1])
    if alias == "lstm":
        model, tokenizer_config, pad_sequences = load_lstm_model()
        sequences = lstm_sequence(text, tokenizer_config, pad_sequences)
        score = float(model.predict(sequences, verbose=0).ravel()[0])
        return int(score >= 0.5), score
    if alias == "distilbert":
        import torch

        model, tokenizer, device = load_distilbert_model()
        encoded = tokenizer([text], truncation=True, padding=True, max_length=128, return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            score = float(torch.softmax(model(**encoded).logits, dim=1)[0, 1].cpu())
        return int(score >= 0.5), score
    raise ValueError(f"Unsupported model: {model_name}")


def metric_label(name: str) -> str:
    return {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-score"}[name]


def render_overview(results: pd.DataFrame, train_data: pd.DataFrame | None) -> None:
    st.header("Overview")
    st.caption("Recorded validation results from the shared stratified 80/20 split (seed 42).")
    best = results.loc[results["f1"].idxmax()]
    cards = st.columns(5)
    cards[0].metric("Training tweets", "7,613")
    cards[1].metric("Test tweets", "3,263")
    cards[2].metric("Evaluated models", str(len(results)))
    cards[3].metric("Best validation F1", f"{best['f1']:.2%}", best["model"])
    cards[4].metric("Kaggle public score", "0.83236", "DistilBERT submission")
    st.info("The Kaggle score is a public leaderboard result and is separate from the validation metrics shown throughout this dashboard.")

    left, right = st.columns(2)
    with left:
        distribution = pd.DataFrame({"Class": ["0 — not disaster", "1 — real disaster"], "Tweets": [4342, 3271]})
        fig = px.pie(distribution, names="Class", values="Tweets", hole=0.55, title="Training target distribution")
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Project workflow")
        st.markdown("**Dataset** → **Preprocessing** → **Model training** → **Evaluation** → **Prediction**")
        st.markdown("This is a binary text-classification problem. Because the classes are moderately imbalanced, accuracy is reported alongside precision, recall, and F1-score.")
        st.caption("Class 1 means the tweet refers to a real disaster; class 0 means it does not.")


def render_comparison(results: pd.DataFrame) -> None:
    st.header("Model comparison")
    st.caption("Measurements come from the recorded experiments. TF-IDF timings were measured locally; LSTM and DistilBERT timings were measured in Colab and are not controlled hardware benchmarks.")
    display_df = results.copy()
    display_df["accuracy"] = display_df["accuracy"].map(lambda value: f"{value:.2%}")
    display_df["precision"] = display_df["precision"].map(lambda value: f"{value:.2%}")
    display_df["recall"] = display_df["recall"].map(lambda value: f"{value:.2%}")
    display_df["f1"] = display_df["f1"].map(lambda value: f"{value:.2%}")
    display_df["training_time_seconds"] = display_df["training_time_seconds"].map(lambda value: f"{value:.2f}s")
    display_df["inference_time_seconds"] = display_df["inference_time_seconds"].map(lambda value: f"{value:.2f}s")
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    metric = st.selectbox("Metric to visualize", ["f1", "accuracy", "precision", "recall"], format_func=metric_label)
    chart_data = results.sort_values(metric, ascending=False)
    fig = px.bar(chart_data, x="model", y=metric, color="model", text_auto=".3f", title=f"{metric_label(metric)} by model")
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

    timing = results.melt(id_vars="model", value_vars=["training_time_seconds", "inference_time_seconds"], var_name="measurement", value_name="seconds")
    timing["measurement"] = timing["measurement"].str.replace("_seconds", "").str.replace("_", " ").str.title()
    fig = px.bar(timing, x="model", y="seconds", color="measurement", barmode="group", title="Recorded training and inference times")
    st.plotly_chart(fig, use_container_width=True)
    st.success("Main takeaway: DistilBERT achieved the highest validation F1-score, while TF-IDF Unigram was substantially faster and remains a practical lightweight baseline.")


def render_live_prediction() -> None:
    st.header("Live tweet classification")
    models = available_models()
    if not models:
        st.error("No model is currently available. Check the files under models/ and install the required inference dependencies.")
        return
    selected = st.selectbox("Select a trained model", list(models))
    if "install" in models[selected]:
        st.warning(models[selected])
    else:
        st.caption(models[selected])
    examples = {
        "Genuine disaster example": "Severe flooding has forced residents to evacuate their homes.",
        "Figurative disaster example": "That presentation was a complete disaster.",
        "Ordinary tweet example": "I am meeting friends for coffee this afternoon.",
    }
    example_choice = st.selectbox("Optional example", ["Choose an example", *examples])
    default_text = "" if example_choice == "Choose an example" else examples[example_choice]
    text = st.text_area("Tweet text", value=default_text, height=130, placeholder="Paste or type a tweet...")
    if st.button("Analyze Tweet", type="primary"):
        if not text.strip():
            st.warning("Enter a non-empty tweet.")
            return
        try:
            prediction, score = predict_with_model(selected, text)
        except Exception as exc:
            st.error(f"Prediction is unavailable for {selected}: {exc}")
            st.info("Install the model's inference dependencies and confirm that its local artifact files are present.")
            return
        label = "Real Disaster" if prediction else "Not a Real Disaster"
        if prediction:
            st.error(f"Prediction: {label}")
        else:
            st.success(f"Prediction: {label}")
        st.write(f"Selected model: **{selected}**")
        if score is not None:
            st.progress(min(max(score, 0.0), 1.0), text=f"Estimated positive-class score: {score:.2%}")
        st.caption("This is a model estimate, not verified real-world information or proof of an emergency.")


def render_analysis() -> None:
    st.header("Model analysis")
    selected = st.selectbox("Confusion matrix model", list(CONFUSION_MATRICES))
    matrix = np.asarray(CONFUSION_MATRICES[selected])
    fig = px.imshow(matrix, text_auto=True, color_continuous_scale="Blues",
                    labels={"x": "Predicted label", "y": "Actual label", "color": "Tweets"},
                    x=["Not disaster (0)", "Real disaster (1)"],
                    y=["Not disaster (0)", "Real disaster (1)"],
                    title=f"{selected} validation confusion matrix")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**False positive:** a non-disaster tweet classified as a real disaster. **False negative:** a real-disaster tweet missed by the model.")
    st.write("Observed failures included figurative language, ambiguous context, misleading disaster keywords, negation, and formatting that requires context beyond isolated words.")


def render_explorer(train_data: pd.DataFrame | None) -> None:
    st.header("Dataset explorer")
    if train_data is None:
        st.warning("train.csv is unavailable, so the explorer is showing only recorded project statistics.")
        return
    target = st.selectbox("Filter by target", ["All", "0 — not disaster", "1 — real disaster"])
    search = st.text_input("Search tweet text")
    filtered = train_data.copy()
    if target != "All":
        filtered = filtered[filtered["target"] == int(target[0])]
    if search.strip():
        filtered = filtered[filtered["text"].fillna("").str.contains(search, case=False, na=False)]
    st.dataframe(filtered[["id", "text", "target"]].head(100), use_container_width=True, hide_index=True)
    text = train_data["text"].fillna("").astype(str)
    summary = pd.DataFrame({"Statistic": ["Rows", "Mean characters", "Median characters"], "Value": [len(train_data), text.str.len().mean(), text.str.len().median()]})
    st.dataframe(summary, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Disaster Tweet Intelligence", page_icon="⚠️", layout="wide")
    st.markdown(
        """<style>
        .stApp { background: #08111f; color: #edf4ff; }
        [data-testid="stSidebar"] { background: #0d1a2d; }
        [data-testid="stMetric"] { background: #101f35; border: 1px solid #233b5d; padding: 12px; border-radius: 12px; }
        h1, h2, h3 { color: #f5f8ff; }
        </style>""",
        unsafe_allow_html=True,
    )
    st.title("Disaster Tweet Intelligence")
    st.caption("Comparing traditional machine learning and deep learning for disaster-related tweet classification")
    results = load_comparison()
    train_data = load_train_data()
    with st.sidebar:
        st.header("Navigation")
        section = st.radio("Go to", ["Overview", "Model comparison", "Live prediction", "Model analysis", "Dataset explorer"])
        st.divider()
        st.caption("Recorded validation split: 6,090 train / 1,523 validation · random seed 42")
    if section == "Overview":
        render_overview(results, train_data)
    elif section == "Model comparison":
        render_comparison(results)
    elif section == "Live prediction":
        render_live_prediction()
    elif section == "Model analysis":
        render_analysis()
    else:
        render_explorer(train_data)


if __name__ == "__main__":
    main()
