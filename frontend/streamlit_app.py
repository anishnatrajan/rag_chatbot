import os
import requests
import streamlit as st

API_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
st.set_page_config(page_title="Multi-PDF RAG Chatbot", page_icon="📚", layout="wide")
st.title("📚 Multi-PDF RAG Chatbot")
st.caption("Upload PDF documents and ask questions grounded in their content.")

with st.sidebar:
    st.header("1. Upload documents")
    uploaded_files = st.file_uploader(
        "Choose one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )
    if st.button("Upload and index PDFs", type="primary", disabled=not uploaded_files):
        try:
            payload = [
                ("files", (file.name, file.getvalue(), "application/pdf"))
                for file in uploaded_files
            ]
            with st.spinner("Extracting text and creating embeddings..."):
                response = requests.post(f"{API_URL}/upload", files=payload, timeout=300)
            response.raise_for_status()
            result = response.json()
            st.success(result.get("message", "Upload complete"))
            for item in result.get("files", []):
                st.write(f"**{item['filename']}** — {item['chunks']} chunks")
                if item.get("message"):
                    st.warning(item["message"])
        except requests.RequestException as exc:
            st.error(f"Upload failed: {exc}")
            if getattr(exc, "response", None) is not None:
                st.error(exc.response.text)

    st.divider()
    st.header("2. Backend status")
    try:
        health = requests.get(f"{API_URL}/health", timeout=5)
        health.raise_for_status()
        data = health.json()
        st.success("Backend connected")
        st.metric("Indexed chunks", data.get("documents_indexed", 0))
    except requests.RequestException:
        st.error("Backend is not reachable.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("View retrieved sources"):
                for source in message["sources"]:
                    st.write(f"- **{source['filename']}**, page {source['page']}")

question = st.chat_input("Ask a question about your uploaded PDFs...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents and generating an answer..."):
                response = requests.post(
                    f"{API_URL}/chat",
                    json={"question": question},
                    timeout=120
                )
            response.raise_for_status()
            result = response.json()
            answer = result.get("answer", "No answer returned.")
            sources = result.get("sources", [])
            st.markdown(answer)
            if sources:
                with st.expander("View retrieved sources"):
                    for source in sources:
                        st.write(f"- **{source['filename']}**, page {source['page']}")
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })
        except requests.RequestException as exc:
            error = f"Request failed: {exc}"
            if getattr(exc, "response", None) is not None:
                error += f"\n\n{exc.response.text}"
            st.error(error)
            st.session_state.messages.append({"role": "assistant", "content": error})
