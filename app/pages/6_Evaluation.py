import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from src import evaluate, pipeline

st.title("6 - Evaluation")
st.caption("التقييم على صور الـ Validation اللي الموديل مشافهاش وقت التدريب.")

source = st.radio("مصدر الصور", ["validation", "kaggle_test"], horizontal=True,
                  format_func=lambda s: "Validation (20%)" if s == "validation" else "Kaggle Test.csv (صور جديدة)")
limit = st.number_input("أقصى عدد صور (0 = الكل)", min_value=0, value=0, step=500)

if st.button("Run evaluation"):
    with st.spinner("بقيّم الموديل..."):
        try:
            st.session_state["eval"] = evaluate.run_evaluation(source, max_images=int(limit) or None)
        except Exception as e:  # عرض سبب المشكلة بدل ما الصفحة تقع
            st.error(f"{type(e).__name__}: {e}")

res = st.session_state.get("eval")
if res:
    m = res["metrics"]
    st.success(f"{m['n_images']} صورة ({m['source']})" +
               (f"، اتخطّت {m['skipped_images']} صورة تالفة" if m["skipped_images"] else ""))
    st.subheader("Metrics")
    st.dataframe(res["summary"], hide_index=True)
    st.subheader("Confusion Matrix")
    norm = st.checkbox("Normalized", value=True)
    st.pyplot(evaluate.plot_confusion_matrix(res["cm"], res["labels"], normalize=norm))
    st.subheader("أكتر الأخطاء")
    st.dataframe(res["top_confusions"], hide_index=True)
    st.subheader("Per-class")
    st.dataframe(res["per_class"].sort_values("f1"), hide_index=True)
else:
    st.info("دوسي Run evaluation.")

st.subheader("Project Flowchart")
st.pyplot(evaluate.flowchart_figure())

st.subheader("جربي صورة جديدة")
up = st.file_uploader("صورة إشارة", type=["png", "jpg", "jpeg", "ppm"])
if up:
    try:
        r = pipeline.predict_bytes(up.read())
        st.image(up, width=160)
        conf = f" ({r['confidence']:.1%})" if r["confidence"] is not None else ""
        st.success(f"{r['name']} [class {r['class_id']}]{conf}")
    except Exception as e:
        st.error(f"{type(e).__name__}: {e}")
