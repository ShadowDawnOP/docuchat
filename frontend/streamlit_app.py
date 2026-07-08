"""
Streamlit chat interface for DocuChat.

This file only handles presentation and HTTP calls to the FastAPI backend —
no PDF parsing, embedding, or LLM logic lives here. Streamlit reruns this
entire script top-to-bottom on every user interaction, so anything that
needs to persist (chat history, uploaded file list) must live in
st.session_state, not as a plain local variable, or it resets constantly.
"""

import requests
import streamlit as st

BACKEND_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="DocuChat", layout="centered")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []


def check_backend_health():
    """Returns (is_reachable, documents_indexed) — checked once per page
    load so connection problems surface immediately, not on first question."""
    try:
        response = requests.get(f"{BACKEND_URL}/health", timeout=5)
        if response.status_code == 200:
            return True, response.json().get("documents_indexed", 0)
        return False, 0
    except requests.exceptions.ConnectionError:
        return False, 0


st.title("DocuChat")
st.caption("Upload a PDF and ask questions about its contents.")

is_healthy, documents_indexed = check_backend_health()

if not is_healthy:
    st.error(
        "Cannot reach the backend server. Make sure it's running "
        "(`uvicorn backend.app:app --reload`) and try refreshing this page."
    )
    st.stop()

with st.sidebar:
    st.subheader("Upload a document")
    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])

    if uploaded_file is not None and uploaded_file.name not in st.session_state.uploaded_files:
        with st.spinner(f"Processing {uploaded_file.name}..."):
            try:
                response = requests.post(
                    f"{BACKEND_URL}/upload",
                    files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
                    timeout=120,
                )
                if response.status_code == 200:
                    data = response.json()
                    st.session_state.uploaded_files.append(uploaded_file.name)
                    st.success(f"{data['filename']}: {data['chunks_stored']} chunks indexed.")
                else:
                    st.error(response.json().get("detail", "Upload failed."))
            except requests.exceptions.ConnectionError:
                st.error("Could not reach the backend. Is it running?")

    if st.session_state.uploaded_files:
        st.subheader("Uploaded documents")
        for name in st.session_state.uploaded_files:
            st.write(f"- {name}")

    st.divider()
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

if not st.session_state.messages and documents_indexed == 0:
    st.info("Upload a PDF in the sidebar to get started.")
elif not st.session_state.messages:
    st.info(f"{documents_indexed} chunks are indexed and ready. Ask a question below.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and not message.get("answer_found", True):
            st.warning(message["content"])
        else:
            st.write(message["content"])

        if message["role"] == "assistant" and message.get("citations"):
            with st.expander("Sources"):
                for citation in message["citations"]:
                    st.write(f"- {citation['source']}, page {citation['page_number']}")

question = st.chat_input("Ask a question about your document...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    f"{BACKEND_URL}/query",
                    json={"question": question},
                    timeout=60,
                )
                if response.status_code == 200:
                    data = response.json()
                    answer_found = data.get("answer_found", True)

                    if answer_found:
                        st.write(data["answer"])
                    else:
                        st.warning(data["answer"])

                    if data.get("citations"):
                        with st.expander("Sources"):
                            for citation in data["citations"]:
                                st.write(f"- {citation['source']}, page {citation['page_number']}")

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": data["answer"],
                        "citations": data.get("citations", []),
                        "answer_found": answer_found,
                    })
                else:
                    error_msg = response.json().get("detail", "Something went wrong.")
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant", "content": error_msg, "citations": [], "answer_found": False,
                    })
            except requests.exceptions.ConnectionError:
                error_msg = "Could not reach the backend. Is it running?"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant", "content": error_msg, "citations": [], "answer_found": False,
                })