"""Streamlit chat interface for the Credit Scoring & Regulation RAG,
calling the FastAPI backend over HTTP."""

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/ask"

st.set_page_config(
    page_title="Credit Scoring & Regulation",
    page_icon=None,
    layout="centered",
)

st.markdown(
    """
    <style>
    .stButton button[kind="primary"] {
        background-color: #0F7A5E;
        border-color: #0F7A5E;
    }
    .stButton button[kind="primary"]:hover {
        background-color: #0c6249;
        border-color: #0c6249;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Credit Scoring & Regulation")
st.caption(
    "Ask questions grounded in academic and regulatory sources on credit scoring. "
    "Questions outside this corpus will be declined."
)

language_choice = st.radio(
    "Response language",
    options=["en", "fr"],
    format_func=lambda code: "English" if code == "en" else "French",
    horizontal=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.markdown(f"- {source}")

question = st.chat_input("Ask a question about credit scoring or regulation...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the corpus..."):
            try:
                response = requests.post(
                    API_URL,
                    json={"question": question, "language": language_choice},
                    timeout=60,
                )
                response.raise_for_status()
                result = response.json()
            except requests.exceptions.RequestException as exc:
                st.error(f"Could not reach the API: {exc}")
                st.stop()

        st.markdown(result["answer"])

        if result["sources"]:
            with st.expander("Sources"):
                for source in result["sources"]:
                    st.markdown(f"- {source}")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        }
    )