#!/usr/bin/env python3
"""
SolidiScan AI - Streamlit interface for running Slither smart contract audits.
Enhanced layout with clearer guidance and richer presentation of findings.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
import html

import pandas as pd
import altair as alt
import torch
from dotenv import load_dotenv
from sklearn.preprocessing import LabelEncoder
import streamlit as st
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# -----------------------------------------------------------------------------
# Page configuration & baseline styling
# -----------------------------------------------------------------------------
st.set_page_config(page_title="SolidiScan AI", page_icon=":shield:", layout="wide")

# -----------------------------------------------------------------------------
# Environment configuration (API keys, model selection)
# -----------------------------------------------------------------------------
load_dotenv()
_OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
_OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
_OPENAI_IMPORT_WARNING_SHOWN = False
_OPENAI_FAILURE_WARNING_SHOWN = False
CLASSIFIER_DIR = Path("model_out/final")
TRAIN_LABELS_PATH = Path("dataset/train.csv")

CUSTOM_CSS = """
<style>
[data-testid="stHeader"] {background-color: transparent;}
[data-testid="stSidebar"] > div:first-child {padding-top: 1.5rem;}
[data-testid="stFileUploader"] section {border: 2px dashed #4b9fea; border-radius: 0.75rem;}
[data-testid="stFileUploader"] section:hover {border-color: #2563eb;}
.metric-label {font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.04em;}
.metric-value {font-size: 1.8rem; font-weight: 700;}
.app-subtitle {font-size: 1rem; color: #556270;}
.code-block {border-radius: 0.5rem;}
.section-label {font-size: 0.9rem; color: #8892a1; margin-bottom: 0.35rem;}
.clear-divider {margin: 1.5rem 0;}
.issue-card {border-radius: 0.75rem; padding: 0.85rem 1rem; margin-bottom: 0.9rem; border-left: 4px solid;}
.issue-critical {background: #fee2e2; border-color: #dc2626;}
.issue-medium {background: #fef3c7; border-color: #d97706;}
.issue-low {background: #dcfce7; border-color: #16a34a;}
.issue-card, .issue-card * {color: #111827 !important;}
.issue-header {display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.35rem;}
.issue-title {font-weight: 600;}
.issue-severity {font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em;}
.issue-body {font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, Courier, monospace; font-size: 0.78rem; white-space: pre-wrap;}
.disclaimer-banner {background: #f1f5f9; border-left: 4px solid #2563eb; padding: 0.85rem 1rem; border-radius: 0.75rem; font-size: 0.85rem; color: #334155; margin-bottom: 1.5rem;}
.severity-card {border-radius: 0.6rem; padding: 0.75rem 0.9rem; margin-bottom: 0.6rem; border-left: 5px solid transparent;}
.severity-critical {background: #fee2e2; border-color: #dc2626;}
.severity-high {background: #fef3c7; border-color: #d97706;}
.severity-medium {background: #e0f2fe; border-color: #0284c7;}
.severity-low {background: #dcfce7; border-color: #16a34a;}
.severity-title {font-weight: 600; text-transform: capitalize; color: #111827;}
.severity-meta {font-size: 0.85rem; color: #1f2937;}
.confidence-bar {width: 100%; height: 12px; background: #e5e7eb; border-radius: 999px; overflow: hidden; margin: 0.3rem 0;}
.confidence-fill {height: 100%; background: #2563eb;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

ISSUE_THEMES = {
    "reentrancy": {
        "title": "Reentrancy risk",
        "severity_label": "Critical",
        "css_class": "issue-critical",
    },
    "lowcalls": {
        "title": "Low-level call usage",
        "severity_label": "Medium",
        "css_class": "issue-medium",
    },
    "compiler_warn": {
        "title": "Compiler guidance",
        "severity_label": "Low",
        "css_class": "issue-low",
    },
    "default": {
        "title": "Analysis note",
        "severity_label": "Info",
        "css_class": "issue-low",
    },
}

SEVERITY_MAP = {
    "reentrancy": ("Critical", "severity-critical"),
    "access_control": ("High", "severity-high"),
    "unchecked_external_call": ("High", "severity-high"),
    "arithmetic": ("Medium", "severity-medium"),
    "denial_of_service": ("Medium", "severity-medium"),
}

@st.cache_resource(show_spinner=False)
def load_classifier():
    if not CLASSIFIER_DIR.exists():
        return None

    try:
        tokenizer = AutoTokenizer.from_pretrained(CLASSIFIER_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(CLASSIFIER_DIR)
        model.eval()
    except Exception as exc:
        st.error(f"Unable to load classifier ({exc}).")
        return None

    label_encoder = LabelEncoder()
    if TRAIN_LABELS_PATH.exists():
        df = pd.read_csv(TRAIN_LABELS_PATH)
        if not df.empty:
            label_encoder.fit(df["label"])
    if not getattr(label_encoder, "classes_", None).size:
        st.warning("Classifier label encoder is empty. Ensure dataset/train.csv exists.")
        return None

    return {"tokenizer": tokenizer, "model": model, "label_encoder": label_encoder}


def classify_contract(text: str):
    resources = load_classifier()
    if not resources:
        return None

    tokenizer = resources["tokenizer"]
    model = resources["model"]
    label_encoder = resources["label_encoder"]

    enc = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=512,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
        ).logits

    probs = torch.nn.functional.softmax(logits, dim=-1).squeeze(0)
    pred_idx = int(torch.argmax(probs))
    pred_label = label_encoder.inverse_transform([pred_idx])[0]
    confidence = float(probs[pred_idx])
    distribution = {
        label_encoder.classes_[i]: float(prob)
        for i, prob in enumerate(probs.tolist())
    }
    return {
        "label": pred_label,
        "confidence": confidence,
        "distribution": distribution,
    }


def detect_pragma_version(source: str) -> str | None:
    match = re.search(r"pragma\s+solidity\s+([^;]+);", source, re.IGNORECASE)
    if not match:
        return None
    version = match.group(1).strip()
    # Remove operators like ^ or >= for compatibility
    version = version.lstrip("^").split(" ")[0]
    return version or None


def generate_llm_explanation(contract_text: str, predicted_label: str) -> str | None:
    prompt = (
        "You are a senior Solidity security auditor. Based on the uploaded contract and the predicted vulnerability "
        f"label `{predicted_label}`, explain why this contract might be suspicious. "
        "Focus on concrete code references (function names, line numbers if obvious) and provide one remediation tip. "
        "Use concise, developer-friendly language.\n\n"
        f"Contract:\n{contract_text}"
    )
    return _call_openai(prompt)


if "classifier_explanation" not in st.session_state:
    st.session_state["classifier_explanation"] = None


def _call_openai(prompt: str) -> str | None:
    if not _OPENAI_API_KEY:
        return None

    global _OPENAI_IMPORT_WARNING_SHOWN
    global _OPENAI_FAILURE_WARNING_SHOWN

    try:
        from openai import OpenAI
    except ImportError:
        if not _OPENAI_IMPORT_WARNING_SHOWN:
            st.warning("Install the `openai` package to enable AI-powered summaries.")
            _OPENAI_IMPORT_WARNING_SHOWN = True
        return None

    try:
        client = OpenAI(api_key=_OPENAI_API_KEY)
        response = client.responses.create(model=_OPENAI_MODEL, input=prompt)
    except Exception as exc:
        if not _OPENAI_FAILURE_WARNING_SHOWN:
            st.warning(f"AI request failed ({exc.__class__.__name__}). Using a rule-based summary instead.")
            _OPENAI_FAILURE_WARNING_SHOWN = True
        return None

    ai_text = getattr(response, "output_text", "")
    return ai_text.strip() if ai_text else None


def _first_meaningful_line(block: str) -> str:
    for line in block.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return block.strip()


def summarize_warnings(
    reentrancy: list[str],
    lowcalls: list[str],
    compiler_warn: list[str],
) -> str:
    bullet_lines = []
    if reentrancy:
        bullet_lines.append(
            f"Reentrancy warnings ({len(reentrancy)}): {_first_meaningful_line(reentrancy[0])}"
        )
    if lowcalls:
        bullet_lines.append(
            f"Low-level call warnings ({len(lowcalls)}): {_first_meaningful_line(lowcalls[0])}"
        )
    if compiler_warn:
        bullet_lines.append(
            f"Compiler guidance ({len(compiler_warn)}): {_first_meaningful_line(compiler_warn[0])}"
        )

    context = "\n".join(f"- {line}" for line in bullet_lines)
    if not context:
        return "Slither did not surface reentrancy, low-level call, or compiler warnings."

    prompt = (
        "Summarize these Solidity static analysis warnings for a developer with limited security experience. "
        "Provide at most three short sentences and include a suggested next step.\n\n"
        f"{context}"
    )
    ai_text = _call_openai(prompt)
    if ai_text:
        return ai_text

    fallback_parts = []
    if reentrancy:
        fallback_parts.append(
            f"Reentrancy alerts ({len(reentrancy)}) suggest adding guards or pull patterns around external calls."
        )
    if lowcalls:
        fallback_parts.append(
            f"Low-level call usage ({len(lowcalls)}) may skip safety checks; consider safer high-level functions."
        )
    if compiler_warn:
        fallback_parts.append(
            f"Compiler guidance ({len(compiler_warn)}) points to updating pragma directives or solc selection."
        )
    if not fallback_parts:
        fallback_parts.append("No notable warnings were detected.")
    return " ".join(fallback_parts)


def generate_issue_explanation(issue_title: str, issue_details: str) -> str | None:
    prompt = (
        "You are a senior smart contract security auditor. Explain the following analysis alert in plain English, "
        "clarify the risk, and recommend one remediation step. Keep the answer under 150 words.\n\n"
        f"Issue category: {issue_title}\n"
        f"Scanner snippet:\n{issue_details.strip()}"
    )
    return _call_openai(prompt)


def render_issue_card(issue_key: str, issue_text: str, index: int) -> None:
    theme = ISSUE_THEMES.get(issue_key, ISSUE_THEMES["default"])
    card_class = theme["css_class"]
    title = theme["title"]
    severity = theme["severity_label"]
    escaped = html.escape(issue_text.strip())
    st.markdown(
        f"""
        <div class="issue-card {card_class}">
            <div class="issue-header">
                <span class="issue-title">{title}</span>
                <span class="issue-severity">{severity}</span>
            </div>
            <pre class="issue-body">{escaped}</pre>
        </div>
        """,
        unsafe_allow_html=True,
    )

    session_key = f"{issue_key}-{index}"
    explanations = st.session_state.setdefault("issue_explanations", {})
    existing = explanations.get(session_key)
    if st.button("Explain this issue", key=f"explain_{session_key}"):
        with st.spinner("Generating explanation..."):
            explanation = generate_issue_explanation(title, issue_text)
        if explanation:
            explanations[session_key] = explanation
            existing = explanation
        else:
            st.info("AI explanation unavailable. Ensure the OpenAI client is installed and API key is configured.")
    if existing:
        st.markdown(f"> {existing}")

st.title("SolidiScan AI - Smart Contract Auditor")
st.caption("Vulnerability insights powered by the **SmartBugs-trained classifier** and optional **AI explanations**.")
st.markdown(
    """
    <div class="disclaimer-banner">
        <strong>Important:</strong> SolidiScan AI is provided for educational support only and does not replace a professional smart contract audit. Always perform comprehensive reviews before deploying to production.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <p class="app-subtitle">
        Upload a Solidity contract to inspect it for reentrancy patterns, risky low-level calls,
        and compiler version issues. SolidiScan bundles Slither to extract findings straight from stderr.
    </p>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Sidebar - workflow hints & configuration
# -----------------------------------------------------------------------------
st.sidebar.header("Classifier Workflow")
st.sidebar.markdown(
    "- Upload a Solidity `.sol` contract.\n"
    "- The SmartBugs-trained classifier predicts the most likely vulnerability class.\n"
    "- An AI explainer (powered by OpenAI) summarizes why the contract looks suspicious."
)

@st.cache_resource(show_spinner=False)
def load_model_status():
    return CLASSIFIER_DIR.exists()

if load_model_status():
    st.sidebar.success("Model loaded")
else:
    st.sidebar.error("model_out/final missing")

# Deprecated Slither configuration retained for reference, but analysis now uses the classifier only.


# -----------------------------------------------------------------------------
# Upload section
# -----------------------------------------------------------------------------
uploaded = st.sidebar.file_uploader("Upload Solidity file", type=["sol"])
main_panel = st.container()

if uploaded:
    uploaded_bytes = uploaded.getvalue()
    contract_text = uploaded_bytes.decode("utf-8", errors="ignore")

    with st.spinner("Running classifier inference..."):
        inference = classify_contract(contract_text)
    if not inference:
        st.error("Classifier resources unavailable. Ensure model_out/final exists.")
    else:
        st.success("Classifier analysis complete.")
        top_predictions = list(
            sorted(inference["distribution"].items(), key=lambda x: x[1], reverse=True)
        )
        st.subheader("Top Predictions")
        for label, prob in top_predictions[:3]:
            st.write(f"- **{label}**: {prob*100:.1f}%")
        confidence_value = min(max(float(inference["confidence"]), 0.0), 1.0)
        st.markdown(
            f"""
            <div class="confidence-bar">
                <div class="confidence-fill" style="width: {confidence_value*100:.1f}%;"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"Primary label confidence: {inference['confidence']*100:.1f}%")

        dist_df = (
            pd.DataFrame.from_dict(inference["distribution"], orient="index", columns=["probability"])
            .sort_values("probability")
        )
        chart = (
            alt.Chart(dist_df.reset_index().rename(columns={"index": "label"}))
            .mark_bar()
            .encode(
                x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("label:N", sort="-x"),
                tooltip=["label", alt.Tooltip("probability:Q", format=".2f")],
            )
            .properties(height=200)
        )
        st.altair_chart(chart, use_container_width=True)

        explanation = st.session_state.get("classifier_explanation")
        narrative = st.session_state.get("classifier_narrative")
        if st.button("Explain this issue with AI"):
            if _OPENAI_API_KEY:
                with st.spinner("Generating explanation..."):
                    explanation = generate_llm_explanation(contract_text, inference["label"])
                st.session_state["classifier_explanation"] = explanation
            else:
                st.info("Set OPENAI_API_KEY to enable AI-generated explanations.")

        if explanation:
            with st.expander("AI Explanation", expanded=True):
                st.write(explanation)
                severity, css_class = SEVERITY_MAP.get(inference["label"], ("Info", "severity-low"))
                st.markdown(
                    f"""
                    <div class="severity-card {css_class}">
                        <div class="severity-title">{severity} severity</div>
                        <div class="severity-meta">Classifier label: {inference["label"]}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

else:
    with main_panel:
        st.info("Upload a Solidity `.sol` file from the sidebar to begin the classification.")
        with st.expander("What gets analyzed?"):
            st.markdown(
                "- Reentrancy risks detected by the SmartBugs-trained classifier.\n"
                "- Use of low-level calls that may bypass safety mechanisms.\n"
                "- Access-control lapses, arithmetic issues, and DoS patterns learned from historical SmartBugs findings."
            )
        st.markdown("Need a sample? Download an example contract from the Solidity docs and give it a try.")
