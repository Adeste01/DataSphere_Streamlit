"""NusaInsight AI Assistant page powered by Groq Chat Completions API."""
from __future__ import annotations

import streamlit as st

from data_utils import read_secret


MAX_HISTORY_MESSAGES = 20


@st.cache_resource(show_spinner=False, max_entries=4)
def _get_groq_client(api_key: str):
    from groq import Groq

    return Groq(api_key=api_key, timeout=30.0, max_retries=1)


def _friendly_groq_error(exc: Exception) -> str:
    status = getattr(exc, "status_code", None)
    if status == 401:
        return "Groq API key is invalid or revoked. Please check your Secrets configuration."
    if status == 403:
        return "Access to the configured Groq model was denied for this project."
    if status == 404:
        return "The configured Groq model was not found."
    if status == 429:
        return "Groq API rate limit reached. Please wait a moment and try again."
    return f"Unable to reach Groq AI right now ({type(exc).__name__}). Check your internet connection."


def render_ai_assistant():
    """Render the NusaInsight AI Assistant page."""
    st.markdown(
        '<div class="ds-eyebrow">NUSAINSIGHT · GENERATIVE AI TUTOR</div>',
        unsafe_allow_html=True,
    )
    st.title("NusaInsight AI Assistant", anchor=False, icon=":material/smart_toy:")
    st.caption(
        "An interactive Data Science and Machine Learning tutor powered by Groq LLM."
    )

    st.subheader("Suggested Questions", anchor=False, icon=":material/lightbulb:")
    st.caption("Click a quick prompt below or type your own question.")

    suggestions = [
        "Explain Regression vs Classification vs Clustering",
        "How does an Artificial Neural Network (MLP) learn?",
        "How do I read Confusion Matrix and F1-score?",
    ]

    cols = st.columns(3, gap="small")
    for i, question in enumerate(suggestions):
        with cols[i]:
            if st.button(
                question,
                key=f"ai_suggestion_{i}",
                width="stretch",
                icon=":material/chat_bubble_outline:",
            ):
                st.session_state.ai_suggested_prompt = question

    header_col, action_col = st.columns([3.2, 1], vertical_alignment="center")
    with header_col:
        st.subheader("Conversation", anchor=False, icon=":material/forum:")
    with action_col:
        if st.button(
            "Clear chat",
            key="clear_ai_chat",
            width="stretch",
            icon=":material/delete_sweep:",
        ):
            st.session_state.ai_messages = [
                {
                    "role": "assistant",
                    "content": "Hello! I am the NusaInsight AI Assistant. What Data Science, Machine Learning, or Deep Learning topic would you like to explore today?",
                }
            ]
            st.session_state.pop("ai_suggested_prompt", None)
            st.rerun()

    if "ai_messages" not in st.session_state:
        st.session_state.ai_messages = [
            {
                "role": "assistant",
                "content": "Hello! I am the NusaInsight AI Assistant. What Data Science, Machine Learning, or Deep Learning topic would you like to explore today?",
            }
        ]

    for message in st.session_state.ai_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    api_key = read_secret("GROQ_API_KEY") or read_secret("groq_api_key")
    model_name = read_secret("GROQ_MODEL", "openai/gpt-oss-120b") or "openai/gpt-oss-120b"
    if not api_key:
        st.error(
            "GROQ_API_KEY was not found. Configure it in `.streamlit/secrets.toml` "
            "or Streamlit Cloud Secrets."
        )
        return

    try:
        client = _get_groq_client(api_key)
    except ImportError:
        st.error("The `groq` library is not installed. Run `pip install -r requirements.txt`.")
        return
    except Exception:
        st.error("Could not initialize the Groq client. Check installation and settings.")
        return

    system_prompt = (
        "You are the NusaInsight AI Assistant, a clear, friendly, and accurate Data Science tutor. "
        "Explain concepts step by step in simple, professional English for university students and learners. "
        "NusaInsight supports location-based real-time Open-Meteo weather/air-quality monitoring, "
        "dataset exploration (scikit-learn, UCI ML Repository, custom CSV), Regression (Linear, Ridge, "
        "Lasso, Decision Tree, Random Forest), Classification (Logistic Regression, Decision Tree, "
        "Random Forest), Clustering (K-Means with 2D PCA), lightweight Deep Learning (Artificial Neural "
        "Networks via MLPClassifier and MLPRegressor), and rule-based community sentiment analysis. "
        "Do not claim to see live app data unless it is explicitly provided in the conversation."
    )

    suggested_prompt = st.session_state.pop("ai_suggested_prompt", None)
    prompt = st.chat_input("Ask a question about Data Science or Machine Learning...")

    if suggested_prompt:
        prompt = suggested_prompt

    if prompt:
        st.session_state.ai_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        recent_history = st.session_state.ai_messages[-MAX_HISTORY_MESSAGES:]

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = client.chat.completions.create(
                        model=model_name,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            *recent_history,
                        ],
                        temperature=0.7,
                        max_completion_tokens=1500,
                    )
                    answer = response.choices[0].message.content if response.choices else ""
                    if not answer or not answer.strip():
                        answer = "Sorry, the AI returned an empty response. Please try again."
                    st.markdown(answer)
                    st.session_state.ai_messages.append(
                        {"role": "assistant", "content": answer}
                    )
                except Exception as exc:
                    st.error(_friendly_groq_error(exc))

    st.caption(
        f"Active model: `{model_name}` via Groq API · Context window limited to the last {MAX_HISTORY_MESSAGES} messages."
    )
