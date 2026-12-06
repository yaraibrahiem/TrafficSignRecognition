"""Member 6: Evaluation page.

All the work happens in src/evaluate.py (and src/pipeline.py); this page only
checks the files are there, runs the evaluation once and shows the results.
"""

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # the figures are sent to the browser, no window needed
import matplotlib.pyplot as plt
import streamlit as st

# Allow importing from src/ when running: streamlit run app/app.py
ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.evaluate import (  # noqa: E402
    TEST_CSV,
    format_summary,
    plot_confusion_matrix,
    plot_misclassified,
    plot_per_class_metrics,
    run_evaluation,
    save_all,
)
from src.pipeline import MODEL_PATH, load_model, model_exists  # noqa: E402

os.chdir(ROOT)

st.set_page_config(page_title="Evaluation", page_icon="📊", layout="wide")
st.title("📊 Evaluation & Integration")
st.write(
    "Final result of the trained model on the official GTSRB **test set** "
    "(data/Test.csv), which was never used for training or for the model comparison."
)


@st.cache_resource
def load_saved_model():
    """Load the trained Pipeline once and keep it in memory."""
    return load_model()


@st.cache_data(show_spinner=False)
def evaluate_on_test_set(n_jobs):
    """Run the evaluation once; the result is reused until the app restarts."""
    return run_evaluation(model=load_saved_model(), n_jobs=n_jobs)


# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Evaluation settings")
    workers = st.selectbox(
        "Feature extraction workers",
        ["All CPU cores (faster)", "One process (slower, safest)"],
        index=0,
    )
    n_jobs = -1 if workers.startswith("All") else 1
    normalize = st.checkbox("Confusion matrix as row percentages", value=False)
    n_examples = st.slider("Misclassified examples to show", 4, 24, 8, step=4)
    st.caption(
        "The first run reads every test image and extracts its features, "
        "so it can take a few minutes. After that the result is cached."
    )
    if st.button("🔄 Recompute"):
        # after retraining or replacing data/Test.csv, throw the cached result away
        evaluate_on_test_set.clear()
        st.rerun()

# ---------- Friendly checks before doing any heavy work ----------
if not model_exists(MODEL_PATH):
    st.error(
        "❌ **Model file not found:** `models/traffic_sign_model.pkl`\n\n"
        "Run `python src/train.py` first: it trains the models and saves the best one. "
        "Then reload this page."
    )
    st.stop()

if not os.path.exists(TEST_CSV):
    st.error(
        "❌ **Test set not found:** `data/Test.csv`\n\n"
        "Download GTSRB and put `Test.csv` and the `Test/` folder inside `data/`. "
        "The test set is kept separate from `data/Train/` on purpose."
    )
    st.stop()

# ---------- Run ----------
try:
    with st.spinner("Evaluating the model on the official test set... (first run takes a few minutes)"):
        result = evaluate_on_test_set(n_jobs)
except FileNotFoundError as exc:
    st.error(f"❌ Missing file: {exc}")
    st.stop()
except Exception as exc:  # any other problem: show it nicely instead of a traceback
    st.error(f"❌ Evaluation failed: {exc}")
    st.stop()

# ---------- Overall metrics ----------
st.subheader("Overall metrics")
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Accuracy", format(result["accuracy"], ".2%"))
c2.metric("Macro F1", format(result["macro_f1"], ".4f"))
c3.metric("Weighted F1", format(result["weighted_f1"], ".4f"))
c4.metric("Macro precision", format(result["macro_precision"], ".4f"))
c5.metric("Macro recall", format(result["macro_recall"], ".4f"))
c6.metric("Test images", result["n_samples"])

st.caption(
    "Macro averages treat all 43 classes equally (fair to the small classes); "
    "weighted averages follow the number of images per class. "
    f"Wrong predictions: **{result['n_misclassified']}** out of **{result['n_samples']}**."
)

# ---------- Confusion matrix ----------
st.subheader("Confusion matrix")
figure = plot_confusion_matrix(result, normalize=normalize)
st.pyplot(figure)
plt.close(figure)
st.caption(
    "Rows are the true class, columns are the predicted class. "
    "The diagonal is correct predictions; everything outside it is a mistake. "
    "The diagonal is much larger than the mistakes, so the colours use a log scale "
    "(or switch to row percentages above)."
)

# ---------- Per-class table ----------
st.subheader("Per-class results")
st.dataframe(result["per_class"], hide_index=True)
st.caption("Low recall on a class means the model misses that sign; low precision means it confuses other signs with it.")

figure = plot_per_class_metrics(result)
st.pyplot(figure)
plt.close(figure)

# ---------- Worst classes and confused pairs ----------
left, right = st.columns(2)
with left:
    st.subheader("Worst classes (lowest F1)")
    st.dataframe(result["worst_classes"], hide_index=True)
with right:
    st.subheader("Most confused pairs")
    if result["most_confused"]:
        st.dataframe(result["most_confused"], hide_index=True)
        st.caption("Read it as: images of the first sign were predicted as the second sign.")
    else:
        st.info("No confusion: every test image was classified correctly.")

# ---------- Misclassified images ----------
st.subheader("Misclassified examples")
st.write(
    "The most confident mistakes first: the model was sure and still got it wrong, "
    "which is what usually happens with blurry images or very similar signs."
)
figure = plot_misclassified(result, n=n_examples)
st.pyplot(figure)
plt.close(figure)

# ---------- Report ----------
with st.expander("📄 Numbers for the report, and saving the figures to docs/"):
    st.code(format_summary(result), language="text")
    st.write(
        "Saving writes `confusion_matrix.png`, `per_class_metrics.png`, "
        "`misclassified_examples.png` and `evaluation_report.csv` into `docs/`."
    )
    if st.button("💾 Save figures and CSV to docs/"):
        saved = save_all(result, n_examples=n_examples)
        written = [os.path.basename(path) for path in saved.values()]
        st.success("Saved into docs/: " + ", ".join("`" + name + "`" for name in written))
