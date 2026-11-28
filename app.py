import re
from pathlib import Path

import joblib
import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="ReviewIQ | Sentiment Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# PROFESSIONAL THEME
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f5f7fb; }
    [data-testid="stHeader"] { background: rgba(245,247,251,.92); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111c36 0%, #18294b 100%);
    }
    [data-testid="stSidebar"] * { color: #edf2ff !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 8px 10px; border-radius: 9px;
    }
    .brand { font-family: Manrope,sans-serif; font-size: 1.55rem; font-weight: 800; color: #fff; }
    .brand-sub { color: #aebbd6; font-size: .78rem; margin-top: -5px; }
    .hero {
        background: linear-gradient(115deg,#172747 0%,#284a78 65%,#3477a8 100%);
        padding: 27px 30px; border-radius: 18px; color: white; margin-bottom: 22px;
        box-shadow: 0 10px 28px rgba(25,48,83,.13);
    }
    .hero h1 { font-family: Manrope,sans-serif; color:white; font-size:1.8rem; margin:0 0 6px 0; }
    .hero p { color:#dce8fa; margin:0; font-size:.95rem; }
    .eyebrow { text-transform:uppercase; letter-spacing:1.6px; font-size:.68rem; font-weight:700; color:#b9d4f7; }
    .section-title { font-family:Manrope,sans-serif; font-weight:800; color:#172747; font-size:1.12rem; margin: 8px 0 12px; }
    .metric-card {
        background:#fff; border:1px solid #e7ebf3; border-radius:15px;
        padding:17px 18px; min-height:112px; box-shadow:0 3px 14px rgba(28,48,79,.035);
    }
    .metric-label { color:#69778e; font-size:.78rem; font-weight:600; }
    .metric-value { color:#172747; font-family:Manrope,sans-serif; font-size:1.65rem; font-weight:800; margin-top:5px; }
    .metric-note { color:#8793a7; font-size:.72rem; margin-top:2px; }
    .panel {
        background:#fff; border:1px solid #e7ebf3; border-radius:15px;
        padding:18px 20px; box-shadow:0 3px 14px rgba(28,48,79,.035);
    }
    .pill { display:inline-block; border-radius:30px; padding:5px 11px; font-size:.75rem; font-weight:700; }
    .positive { background:#e5f7ef; color:#168454; }
    .neutral { background:#fff4dc; color:#a66b00; }
    .negative { background:#ffebeb; color:#c13d48; }
    .muted { color:#77849a; font-size:.82rem; }
    div[data-testid="stDataFrame"] { border:1px solid #e7ebf3; border-radius:12px; overflow:hidden; }
    .stButton > button, .stDownloadButton > button {
        border-radius:10px; font-weight:700; min-height:42px;
    }
    .stButton > button[kind="primary"] { background:#245b91; border-color:#245b91; }
    h1,h2,h3 { font-family:Manrope,sans-serif !important; color:#172747; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# MODEL + NLP RESOURCES
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"


@st.cache_resource
def setup_nlp():
    for package in ("punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"):
        nltk.download(package, quiet=True)
    words = set(stopwords.words("english")) - {"not", "no", "nor", "never"}
    return words, WordNetLemmatizer()


@st.cache_resource
def load_artifacts():
    vectorizer_path = MODEL_DIR / "tfidf_vectorizer.pkl"
    model_path = MODEL_DIR / "lr_tfidf_model.pkl"
    if not vectorizer_path.exists() or not model_path.exists():
        missing = [str(p) for p in (vectorizer_path, model_path) if not p.exists()]
        raise FileNotFoundError("Required model file(s) not found: " + ", ".join(missing))
    return joblib.load(vectorizer_path), joblib.load(model_path)


try:
    stop_words, lemmatizer = setup_nlp()
    vectorizer, model = load_artifacts()
except Exception as exc:
    st.error(f"Could not initialize the sentiment model: {exc}")
    st.info("Keep `tfidf_vectorizer.pkl` and `lr_tfidf_model.pkl` inside the `model` folder next to this app.py file.")
    st.stop()


def preprocess_input(text):
    text = str(text).replace("The media could not be loaded.", " ")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    contractions = {
        "can't": "cannot", "won't": "will not", "don't": "do not",
        "doesn't": "does not", "didn't": "did not", "isn't": "is not",
        "aren't": "are not", "wasn't": "was not", "weren't": "were not",
        "haven't": "have not", "hasn't": "has not", "hadn't": "had not",
        "wouldn't": "would not", "shouldn't": "should not",
        "couldn't": "could not", "mustn't": "must not", "n't": " not",
    }
    for contraction, expanded in contractions.items():
        text = re.sub(re.escape(contraction), expanded, text, flags=re.IGNORECASE)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)


def predict_reviews(texts):
    cleaned = [preprocess_input(text) for text in texts]
    vectors = vectorizer.transform(cleaned)
    predictions = model.predict(vectors)
    probabilities = model.predict_proba(vectors)
    result = pd.DataFrame({
        "Predicted_Sentiment": predictions,
        "Confidence_%": (probabilities.max(axis=1) * 100).round(1),
    })
    return result, probabilities


def sentiment_count(data):
    order = ["Positive", "Neutral", "Negative"]
    return data["Predicted_Sentiment"].value_counts().reindex(order, fill_value=0)


def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def sentiment_pill(label):
    cls = {"Positive": "positive", "Neutral": "neutral", "Negative": "negative"}.get(label, "neutral")
    return f'<span class="pill {cls}">{label}</span>'


def page_header(title, subtitle):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">CUSTOMER EXPERIENCE INTELLIGENCE</div>'
        f'<h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand">◈ ReviewIQ</div><div class="brand-sub">SENTIMENT INTELLIGENCE PLATFORM</div>', unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio(
        "WORKSPACE",
        ["Executive Overview", "Analyze a Review", "Bulk Analysis", "Model Performance"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown("**DEPLOYED MODEL**")
    st.caption("Logistic Regression · TF-IDF")
    st.markdown("**TASK**")
    st.caption("Positive / Neutral / Negative")
    st.markdown("---")
    st.caption("ReviewIQ · Sentiment Analytics")


# ---------------------------------------------------------
# EXECUTIVE OVERVIEW
# ---------------------------------------------------------
if page == "Executive Overview":
    page_header("Executive Overview", "A clear view of customer sentiment, review volume, and model confidence.")

    data = st.session_state.get("analysis_df")
    if data is None or data.empty:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### Your analytics workspace is ready")
        st.write("Upload a customer review CSV or Excel file from **Bulk Analysis** to populate the dashboard with live sentiment insights.")
        st.write("You can also test an individual customer review from **Analyze a Review**.")
        st.markdown('</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("SENTIMENT CLASSES", "03", "Positive · Neutral · Negative")
        with c2:
            metric_card("PREDICTION ENGINE", "TF-IDF", "Logistic Regression")
        with c3:
            metric_card("ANALYTICS MODE", "Live", "Populated after dataset analysis")
    else:
        counts = sentiment_count(data)
        total = len(data)
        positive_pct = counts["Positive"] / total * 100
        negative_pct = counts["Negative"] / total * 100
        avg_conf = data["Confidence_%"].mean()
        k1, k2, k3, k4 = st.columns(4)
        with k1: metric_card("TOTAL REVIEWS", f"{total:,}", "Analyzed customer records")
        with k2: metric_card("POSITIVE SENTIMENT", f"{positive_pct:.1f}%", f'{counts["Positive"]:,} reviews')
        with k3: metric_card("NEGATIVE SENTIMENT", f"{negative_pct:.1f}%", f'{counts["Negative"]:,} reviews')
        with k4: metric_card("AVG. CONFIDENCE", f"{avg_conf:.1f}%", "Mean model probability")

        st.markdown('<div class="section-title">Sentiment intelligence</div>', unsafe_allow_html=True)
        left, right = st.columns([1.05, 1])
        with left:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**Sentiment distribution**")
            chart_data = pd.DataFrame({"Sentiment": counts.index, "Reviews": counts.values})
            st.bar_chart(chart_data.set_index("Sentiment"), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with right:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**Sentiment share**")
            st.write(pd.DataFrame({"Share (%)": (counts / total * 100).round(1)}))
            st.markdown('</div>', unsafe_allow_html=True)

        low, high = st.columns(2)
        with low:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**Prediction confidence bands**")
            bins = pd.cut(data["Confidence_%"], bins=[0, 50, 70, 85, 100], labels=["0–50%", "51–70%", "71–85%", "86–100%"], include_lowest=True)
            st.bar_chart(bins.value_counts().sort_index())
            st.markdown('</div>', unsafe_allow_html=True)
        with high:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**Latest analyzed reviews**")
            display_cols = [c for c in ["Predicted_Sentiment", "Confidence_%"] if c in data.columns]
            st.dataframe(data[display_cols].tail(8), use_container_width=True, hide_index=True)
            st.markdown('</div>', unsafe_allow_html=True)


# ---------------------------------------------------------
# SINGLE REVIEW ANALYSIS
# ---------------------------------------------------------
elif page == "Analyze a Review":
    page_header("Review Analyzer", "Classify an individual review and inspect the model's confidence across all sentiment classes.")
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    review = st.text_area("CUSTOMER REVIEW", height=160, placeholder="Example: The product quality is excellent, delivery was quick, and I am very happy with my purchase.")
    analyze = st.button("Analyze sentiment", type="primary", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if analyze:
        if not review.strip():
            st.warning("Please enter a review before analyzing.")
        else:
            result, probabilities = predict_reviews([review])
            prediction = result.loc[0, "Predicted_Sentiment"]
            confidence = result.loc[0, "Confidence_%"]
            st.markdown("### Prediction result")
            st.markdown(f'{sentiment_pill(prediction)} &nbsp; **{confidence:.1f}% confidence**', unsafe_allow_html=True)
            p1, p2 = st.columns([1, 1.2])
            with p1:
                metric_card("PREDICTED SENTIMENT", prediction.upper(), "Logistic Regression · TF-IDF")
                metric_card("CONFIDENCE SCORE", f"{confidence:.1f}%", "Highest predicted class probability")
            with p2:
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.markdown("**Class probability breakdown**")
                probability_df = pd.DataFrame({"Probability": probabilities[0]}, index=model.classes_)
                st.bar_chart(probability_df, horizontal=True)
                st.markdown('</div>', unsafe_allow_html=True)
            with st.expander("View preprocessing output"):
                st.write(preprocess_input(review))


# ---------------------------------------------------------
# BULK DATASET ANALYSIS
# ---------------------------------------------------------
elif page == "Bulk Analysis":
    page_header("Bulk Review Analysis", "Upload customer feedback, select the review field, and generate sentiment predictions at scale.")
    uploaded_file = st.file_uploader("Upload review dataset", type=["csv", "xlsx"], help="Supported formats: CSV and Excel (.xlsx).")
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file) if uploaded_file.name.lower().endswith(".csv") else pd.read_excel(uploaded_file)
            if df.empty:
                st.warning("The uploaded file contains no rows.")
            else:
                st.success(f"Dataset loaded successfully · {len(df):,} rows · {len(df.columns)} columns")
                col_names = df.columns.tolist()
                default_idx = col_names.index("body") if "body" in col_names else 0
                review_col = st.selectbox("Select review text column", col_names, index=default_idx)
                title_col = None
                if "title" in col_names and review_col != "title":
                    if st.checkbox("Combine title with review text", value=True):
                        title_col = "title"

                if st.button("Run sentiment analysis", type="primary", use_container_width=True):
                    with st.spinner("Processing reviews and generating predictions..."):
                        raw_texts = df[review_col].fillna("").astype(str)
                        if title_col:
                            raw_texts = df[title_col].fillna("").astype(str) + " " + raw_texts
                        predictions, _ = predict_reviews(raw_texts.tolist())
                        analyzed = df.copy()
                        analyzed["Predicted_Sentiment"] = predictions["Predicted_Sentiment"]
                        analyzed["Confidence_%"] = predictions["Confidence_%"]
                        st.session_state["analysis_df"] = analyzed
                        st.session_state["source_name"] = uploaded_file.name
                    st.success("Analysis completed. Your Executive Overview has been updated.")

                analyzed = st.session_state.get("analysis_df")
                if analyzed is not None and st.session_state.get("source_name") == uploaded_file.name:
                    counts = sentiment_count(analyzed)
                    total = len(analyzed)
                    a, b, c, d = st.columns(4)
                    with a: metric_card("TOTAL REVIEWS", f"{total:,}", "Rows analyzed")
                    with b: metric_card("POSITIVE", f'{counts["Positive"]:,}', f'{counts["Positive"]/total*100:.1f}% of total')
                    with c: metric_card("NEUTRAL", f'{counts["Neutral"]:,}', f'{counts["Neutral"]/total*100:.1f}% of total')
                    with d: metric_card("NEGATIVE", f'{counts["Negative"]:,}', f'{counts["Negative"]/total*100:.1f}% of total')

                    st.markdown("### Results explorer")
                    f1, f2 = st.columns([1, 2])
                    with f1:
                        sentiment_filter = st.multiselect("Filter sentiment", ["Positive", "Neutral", "Negative"], default=["Positive", "Neutral", "Negative"])
                    with f2:
                        search_text = st.text_input("Search in uploaded data", placeholder="Type a keyword...")
                    filtered = analyzed[analyzed["Predicted_Sentiment"].isin(sentiment_filter)]
                    if search_text:
                        searchable = filtered.astype(str).apply(lambda col: col.str.contains(search_text, case=False, na=False))
                        filtered = filtered[searchable.any(axis=1)]
                    st.caption(f"Showing {len(filtered):,} of {len(analyzed):,} records")
                    st.dataframe(filtered, use_container_width=True, hide_index=True)
                    csv_data = analyzed.to_csv(index=False).encode("utf-8-sig")
                    st.download_button("Download all predictions as CSV", csv_data, "sentiment_predictions.csv", "text/csv", use_container_width=True)
                    rating_cols = [col for col in df.columns if "rating" in col.lower()]
                    if rating_cols:
                        st.markdown("### Rating vs. predicted sentiment")
                        rating_col = st.selectbox("Rating field", rating_cols)
                        st.dataframe(pd.crosstab(analyzed[rating_col], analyzed["Predicted_Sentiment"]), use_container_width=True)
        except Exception as exc:
            st.error(f"Unable to read or analyze this file: {exc}")


# ---------------------------------------------------------
# MODEL PERFORMANCE
# ---------------------------------------------------------
# ---------------------------------------------------------
# MODEL PERFORMANCE
# ---------------------------------------------------------
elif page == "Model Performance":

    page_header(
        "Model Performance",
        "Compare machine learning and deep learning models using test-set evaluation metrics."
    )

    comparison_path = MODEL_DIR / "model_comparison.csv"

    if comparison_path.exists():

        try:
            # Load model comparison results
            comp_df = pd.read_csv(comparison_path)

            # Check required Model column
            if "Model" not in comp_df.columns:
                st.error("The comparison CSV must contain a 'Model' column.")

            else:

                # -----------------------------------------
                # MODEL PERFORMANCE TABLE
                # -----------------------------------------
                st.markdown(
                    '<div class="section-title">Model Evaluation Results</div>',
                    unsafe_allow_html=True
                )

                st.markdown('<div class="panel">', unsafe_allow_html=True)

                st.dataframe(
                    comp_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.markdown('</div>', unsafe_allow_html=True)

                # -----------------------------------------
                # AVAILABLE METRICS
                # -----------------------------------------
                metric_candidates = [
                    "Accuracy",
                    "Macro Precision",
                    "Macro Recall",
                    "Macro F1"
                ]

                available_metrics = [
                    col for col in metric_candidates
                    if col in comp_df.columns
                ]

                if not available_metrics:

                    st.warning(
                        "No supported evaluation metrics found in CSV."
                    )

                else:

                    # -----------------------------------------
                    # INTERACTIVE METRIC SELECTION
                    # -----------------------------------------
                    st.markdown("### Performance Metric Comparison")

                    selected_metrics = st.multiselect(
                        "Select metrics to compare",
                        available_metrics,
                        default=available_metrics
                    )

                    # -----------------------------------------
                    # GROUPED BAR CHART
                    # -----------------------------------------
                    if selected_metrics:

                        chart_df = comp_df.set_index("Model")[
                            selected_metrics
                        ]

                        st.markdown('<div class="panel">', unsafe_allow_html=True)

                        st.markdown("**Model-wise Performance Comparison**")

                        st.bar_chart(
                            chart_df,
                            use_container_width=True,
                            stack=False
                        )

                        st.markdown('</div>', unsafe_allow_html=True)

                    else:
                        st.info("Please select at least one metric.")

                # -----------------------------------------
                # BEST MODEL HIGHLIGHTS
                # -----------------------------------------
                st.markdown("### Best Model Performance")

                highlight_metrics = [
                    "Accuracy",
                    "Macro Precision",
                    "Macro Recall",
                    "Macro F1"
                ]

                existing_highlights = [
                    col for col in highlight_metrics
                    if col in comp_df.columns
                ]

                if existing_highlights and not comp_df.empty:

                    cols = st.columns(len(existing_highlights))

                    for i, metric in enumerate(existing_highlights):

                        # Convert metric values to numeric
                        values = pd.to_numeric(
                            comp_df[metric],
                            errors="coerce"
                        )

                        if values.notna().any():

                            best_idx = values.idxmax()
                            best_model = comp_df.loc[best_idx, "Model"]
                            best_score = values.loc[best_idx]

                            with cols[i]:

                                metric_card(
                                    f"BEST {metric.upper()}",
                                    f"{best_score:.4f}",
                                    str(best_model)
                                )

                # -----------------------------------------
                # DEPLOYED MODEL INFORMATION
                # -----------------------------------------
                st.markdown("---")

                st.markdown(
                    """
                    <div class="panel">
                        <h3>Deployed Model</h3>
                        <h2 style="color:#245b91;">
                            Logistic Regression + TF-IDF
                        </h2>
                        <p style="color:#77849a;">
                            Selected for lightweight deployment and
                            sentiment prediction on customer reviews.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        except Exception as exc:

            st.error(
                f"Could not load model performance results: {exc}"
            )

    else:

        st.warning(
            "Model comparison file not found."
        )

        st.code(
            "model/model_comparison.csv"
        )

        st.info(
            "Export your model evaluation results from your notebook "
            "and save them inside the model folder."
        )

        st.code(
            "results_df.to_csv('model/model_comparison.csv', index=False)"
        )