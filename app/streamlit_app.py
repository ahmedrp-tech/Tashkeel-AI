
import sys
import json
import time
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.final_evaluation import (
    load_system,
    predict_block,
)

from src.evaluation.evaluate_optimized import (
    strip_diacritics,
    normalize,
)

from src.evaluation.evaluation_pipeline import (
    validate_prediction,
)


MODEL = "qwen-0.5b"
RUN_NAME = "qwen-0.5b-main-5000"

st.set_page_config(
    page_title="Tashkeel AI",
    page_icon="📖",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        max-width: 1150px;
    }
    textarea {
        direction: rtl;
        text-align: right;
        font-size: 20px !important;
        line-height: 2 !important;
    }
    [data-testid="stMetric"] {
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():

    return load_system(
        "fine-tuned",
        MODEL,
        RUN_NAME,
    )


def diacritize(text):

    model, tokenizer = get_model()

    lines = normalize(text).split("\n")

    prepared = [
        strip_diacritics(line)
        for line in lines
    ]

    indices = [
        index
        for index, line in enumerate(prepared)
        if line.strip()
    ]

    samples = [
        {"input": prepared[index]}
        for index in indices
    ]

    outputs = [""] * len(lines)

    if samples:

        predictions = predict_block(
            model,
            tokenizer,
            samples,
            batch_size=16,
            chunk_tokens=45,
        )

        for index, prediction in zip(
            indices,
            predictions,
        ):

            outputs[index] = prediction

    safe_outputs = outputs.copy()
    invalid_lines = []

    for index in indices:

        valid, status = validate_prediction(
            prepared[index],
            outputs[index],
        )

        if not valid:

            invalid_lines.append({
                "line": index + 1,
                "status": status,
            })

            safe_outputs[index] = prepared[index]

    return {
        "raw_output": "\n".join(outputs),
        "safe_output": "\n".join(safe_outputs),
        "invalid_lines": invalid_lines,
        "total_lines": len(indices),
    }


def load_report(path):

    if path.exists():

        return json.loads(
            path.read_text(encoding="utf-8")
        )

    return None


def show_benchmark():

    path = (
        ROOT
        / "results"
        / "metrics"
        / "final"
        / "qwen-0.5b-main-5000_test_2500_v1"
        / "comparison.json"
    )

    report = load_report(path)

    if report is None:

        st.warning("Benchmark results not found.")
        return

    st.subheader("Official Test Results")

    st.dataframe(
        report,
        hide_index=True,
        use_container_width=True,
    )

    st.bar_chart(
        {
            row["system"]: row["DER_with_CE"]
            for row in report
        }
    )

    st.caption(
        "DER scores include the fallback policy "
        "for invalid model outputs."
    )


with st.sidebar:

    st.title("Tashkeel AI")

    st.markdown("### Model Information")

    st.write("Qwen2.5-0.5B-Instruct")
    st.write("SFT + QLoRA")
    st.write("4-bit NF4 Quantization")
    st.write("Training Samples: 5,000")
    st.write("Epochs: 2")

    st.divider()

    st.info(
        "Arabic NLP Project — "
        "Automatic Text Diacritisation"
    )


st.title("تَشْكِيل | Tashkeel AI")

st.caption(
    "Arabic Text Diacritisation "
    "using a Fine-tuned Large Language Model"
)

tab1, tab2, tab3 = st.tabs([
    "Text Diacritisation",
    "Benchmark Results",
    "About",
])


with tab1:

    st.subheader("تشكيل النصوص العربية")

    source_text = st.text_area(
        "أدخل النص العربي",
        placeholder="اكتب النص المراد تشكيله هنا...",
        height=220,
        max_chars=10000,
    )

    st.caption(
        "Existing diacritics are removed before "
        "inference to match the training format."
    )

    if st.button(
        "تشكيل النص | Diacritise",
        type="primary",
        use_container_width=True,
    ):

        if not source_text.strip():

            st.warning("من فضلك أدخل نصًا عربيًا.")

        else:

            try:

                with st.spinner(
                    "جاري تشكيل النص..."
                ):

                    start = time.perf_counter()

                    result = diacritize(source_text)

                    elapsed = (
                        time.perf_counter() - start
                    )

                    st.session_state["result"] = result
                    st.session_state["elapsed"] = elapsed

            except Exception as error:

                st.error(f"Error: {error}")

    if "result" in st.session_state:

        result = st.session_state["result"]

        invalid_count = len(
            result["invalid_lines"]
        )

        total = result["total_lines"]

        valid_count = total - invalid_count

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Valid Lines",
            f"{valid_count}/{total}",
        )

        col2.metric(
            "Invalid Lines",
            invalid_count,
        )

        col3.metric(
            "Processing Time",
            f"{st.session_state['elapsed']:.2f}s",
        )

        if invalid_count == 0:

            st.success(
                "تم الحفاظ على الحروف الأصلية."
            )

        else:

            st.warning(
                "بعض الأسطر غيّر الموديل حروفها. "
                "تم استخدام النص الأصلي بدون تشكيل "
                "لهذه الأسطر في النتيجة الآمنة."
            )

        st.text_area(
            "النص الناتج",
            value=result["safe_output"],
            height=220,
            disabled=True,
            key="safe_result",
        )

        st.download_button(
            "Download Result",
            data=result["safe_output"],
            file_name="tashkeel_result.txt",
            mime="text/plain",
            use_container_width=True,
        )

        with st.expander(
            "Raw Model Output"
        ):

            st.text(
                result["raw_output"]
            )

            if result["invalid_lines"]:

                st.write(
                    result["invalid_lines"]
                )


with tab2:

    show_benchmark()

    robustness = load_report(
        ROOT
        / "results"
        / "metrics"
        / "robustness"
        / "robustness_summary.json"
    )

    if robustness is not None:

        st.subheader("Robustness Testing")

        st.dataframe(
            robustness,
            hide_index=True,
            use_container_width=True,
        )

    breakdown = load_report(
        ROOT
        / "results"
        / "error_analysis"
        / "diacritic_breakdown"
        / "diacritic_analysis.json"
    )

    if breakdown is not None:

        st.subheader(
            "Diacritic Error Breakdown"
        )

        st.dataframe(
            breakdown["fine-tuned"]
            ["all"]["per_diacritic"],
            hide_index=True,
            use_container_width=True,
        )


with tab3:

    st.subheader("About Tashkeel AI")

    st.markdown(
        """
        Tashkeel AI is an Arabic NLP project
        designed to restore diacritics to
        undiacritised Arabic text.

        ### Technologies

        - Python
        - PyTorch
        - Hugging Face Transformers
        - PEFT and QLoRA
        - Qwen2.5-0.5B-Instruct
        - Streamlit

        ### Evaluation

        - Diacritic Error Rate (DER)
        - Word Error Rate (WER)
        - Sentence Error Rate (SER)
        - Base-letter Preservation
        - Diacritic Error Breakdown
        - Robustness Testing

        ### Limitations

        The model may change Arabic base letters
        or struggle with modern Arabic and
        partially diacritised text.
        """
    )
