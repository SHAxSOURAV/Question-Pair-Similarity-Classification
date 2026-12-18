"""Streamlit web application for Question Pair Similarity Classification."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.predict import IMAGES_DIR, load_bundle, predict_batch, predict_pair

st.set_page_config(
    page_title="Question Pair Similarity",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLE_PAIRS = {
    "Duplicate Example": (
        "How can I learn Python programming fast?",
        "What is the fastest way to learn Python?",
    ),
    "Not Duplicate Example": (
        "How do I bake a chocolate cake at home?",
        "What is the best laptop for software engineering?",
    ),
}

BENCHMARK_TABLE = pd.DataFrame(
    [
        {"Model": "Siamese LSTM (Learned)*", "Accuracy": "82.0%", "Precision (Dup)": "76.0%", "Recall (Dup)": "77.0%", "F1 (Dup)": "76.0%"},
        {"Model": "Siamese LSTM (GloVe 300d)*", "Accuracy": "76.0%", "Precision (Dup)": "62.0%", "Recall (Dup)": "85.0%", "F1 (Dup)": "72.0%"},
        {"Model": "Logistic Regression (TF-IDF)", "Accuracy": "75.12%", "Precision (Dup)": "72.31%", "Recall (Dup)": "52.90%", "F1 (Dup)": "61.10%"},
        {"Model": "Linear SVM (TF-IDF, balanced)", "Accuracy": "71.92%", "Precision (Dup)": "59.80%", "Recall (Dup)": "73.12%", "F1 (Dup)": "65.79%"},
        {"Model": "Random Forest (TF-IDF)*", "Accuracy": "67.39%", "Precision (Dup)": "—", "Recall (Dup)": "—", "F1 (Dup)": "—"},
    ]
)


@st.cache_resource(show_spinner="Loading TF-IDF vectorizer & models...")
def get_bundle() -> dict:
    return load_bundle()


def _set_sample(q1: str, q2: str) -> None:
    st.session_state["q1_input"] = q1
    st.session_state["q2_input"] = q2
    st.session_state["last_pair_result"] = None


def _template_csv() -> bytes:
    return pd.DataFrame(
        [
            {"question1": q1, "question2": q2}
            for q1, q2 in SAMPLE_PAIRS.values()
        ]
    ).to_csv(index=False).encode("utf-8")


def main() -> None:
    try:
        bundle = get_bundle()
    except Exception as exc:
        st.error(f"Failed to load models: {exc}")
        st.stop()

    model_names = list(bundle["models"].keys())
    default_q1, default_q2 = SAMPLE_PAIRS["Duplicate Example"]
    st.session_state.setdefault("q1_input", default_q1)
    st.session_state.setdefault("q2_input", default_q2)
    st.session_state.setdefault("last_pair_result", None)

    # Sidebar
    with st.sidebar:
        st.header("Model Settings")
        model_name = st.selectbox("Classifier", options=model_names)
        threshold = st.slider(
            "Duplicate cutoff",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )

        st.divider()
        st.subheader("Sample Pairs")
        for label, (sq1, sq2) in SAMPLE_PAIRS.items():
            if st.button(f"Load {label}", use_container_width=True):
                _set_sample(sq1, sq2)
                st.rerun()

        st.divider()
        st.caption(
            "Lightweight deployment ships **TF-IDF + Logistic Regression & Linear SVM** (~3.4 MB total)."
        )

    st.title("Question Pair Similarity Classifier")
    st.markdown(
        "Check whether two questions carry the same meaning using lightweight **TF-IDF + Linear ML** models "
        "trained on the Quora Question Pairs dataset."
    )

    tab_single, tab_batch, tab_bench = st.tabs(
        ["Compare Two Questions", "Batch CSV Scoring", "Model Benchmarks"]
    )

    # --- Tab 1: Single pair ---
    with tab_single:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            q1 = st.text_area("Question 1", key="q1_input", height=110)
        with c2:
            q2 = st.text_area("Question 2", key="q2_input", height=110)

        if st.button("Check Similarity", type="primary", use_container_width=True):
            try:
                st.session_state["last_pair_result"] = predict_pair(
                    q1,
                    q2,
                    bundle,
                    model_name=model_name,
                    threshold=threshold,
                )
            except Exception as exc:
                st.warning(str(exc))

        res = st.session_state.get("last_pair_result")
        if res is not None:
            st.divider()
            if res["is_duplicate"]:
                st.success(f"**{res['label']}** ({res['model_name']})")
            else:
                st.info(f"**{res['label']}** ({res['model_name']})")

            m1, m2, m3 = st.columns(3)
            m1.metric("Duplicate Score", f"{res['percentage']:.1f}%")
            m2.metric("Word Overlap (Jaccard)", f"{res['jaccard_percentage']:.1f}%")
            m3.metric("Shared Content Words", res["shared_count"])

            st.progress(min(max(res["probability"], 0.0), 1.0))
            st.caption(res["score_note"])

            if res["shared_words"]:
                st.markdown("**Shared keywords:** " + ", ".join(f"`{w}`" for w in res["shared_words"]))
            else:
                st.caption("No shared non-stopword keywords found.")

    # --- Tab 2: Batch CSV ---
    with tab_batch:
        st.subheader("Batch Duplicate Scoring")
        st.markdown("Upload a CSV containing `question1` and `question2` columns.")
        st.download_button(
            "Download Sample CSV Template",
            data=_template_csv(),
            file_name="sample_question_pairs.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded is not None:
            try:
                df_in = pd.read_csv(uploaded)
                scored = predict_batch(df_in, bundle, model_name=model_name, threshold=threshold)
            except Exception as exc:
                st.error(f"Could not score CSV: {exc}")
            else:
                dups = int((scored["prediction"] == "Duplicate").sum())
                k1, k2, k3 = st.columns(3)
                k1.metric("Total Pairs", f"{len(scored):,}")
                k2.metric("Predicted Duplicate", f"{dups:,}")
                k3.metric("Avg Score", f"{scored['duplicate_pct'].mean():.1f}%")
                st.dataframe(scored, use_container_width=True)
                st.download_button(
                    "Download Scored CSV",
                    data=scored.to_csv(index=False).encode("utf-8"),
                    file_name="similarity_predictions.csv",
                    mime="text/csv",
                    type="primary",
                )

    # --- Tab 3: Benchmarks ---
    with tab_bench:
        st.subheader("5-Model Comparison (Quora Test Split, ~80.8k Pairs)")
        st.dataframe(BENCHMARK_TABLE, use_container_width=True, hide_index=True)
        st.caption(
            "*Heavy models (`Siamese LSTM`, `Siamese GloVe 101 MB`, `Random Forest 24 MB`) are documented "
            "from `notebooks/train_model.ipynb` and excluded from Git to keep this repo lightweight (~7 MB)."
        )

        eval_dir = IMAGES_DIR / "model_evaluation"
        if eval_dir.exists():
            imgs = sorted(eval_dir.glob("*.png"))
            if imgs:
                st.subheader("Saved Evaluation Plots")
                cols = st.columns(2)
                for idx, img_path in enumerate(imgs):
                    with cols[idx % 2]:
                        st.image(str(img_path), caption=img_path.stem.replace("_", " "), use_container_width=True)


if __name__ == "__main__":
    main()
