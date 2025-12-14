import streamlit as st
import uuid
import os
import shutil
import logging

from langchain_utils import get_rag_chain
from db_utils import (
    insert_application_logs,
    get_chat_history,
    get_all_documents,
    insert_document_record,
    delete_document_record
)
from chroma_utils import index_document_to_chroma, delete_doc_from_chroma

# --------------------------------------------------
# Logging
# --------------------------------------------------
logging.basicConfig(filename="app.log", level=logging.INFO)

# --------------------------------------------------
# Streamlit Page Config
# --------------------------------------------------
st.set_page_config(
    page_title="RAG Chatbot",
    layout="wide"
)

st.title("📄 RAG Chatbot Application")

# --------------------------------------------------
# Session Initialization
# --------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "model" not in st.session_state:
    st.session_state.model = "gpt-4o-mini"

# --------------------------------------------------
# Sidebar Configuration
# --------------------------------------------------
st.sidebar.header("⚙️ Configuration")

st.session_state.model = st.sidebar.selectbox(
    "Select LLM Model",
    options=["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"]
)

st.sidebar.write(f"Session ID:")
st.sidebar.code(st.session_state.session_id)

# --------------------------------------------------
# Chat Section
# --------------------------------------------------
st.subheader("💬 Chat")

user_question = st.text_input("Ask a question:")

if st.button("Ask"):
    if not user_question.strip():
        st.warning("Please enter a question.")
    else:
        logging.info(
            f"Session ID: {st.session_state.session_id}, "
            f"User Query: {user_question}, "
            f"Model: {st.session_state.model}"
        )

        chat_history = get_chat_history(st.session_state.session_id)

        rag_chain = get_rag_chain(st.session_state.model)

        answer = rag_chain.invoke({
            "input": user_question,
            "chat_history": chat_history
        })

        insert_application_logs(
            st.session_state.session_id,
            user_question,
            answer,
            st.session_state.model
        )

        logging.info(
            f"Session ID: {st.session_state.session_id}, AI Response: {answer}"
        )

        st.markdown("### 🤖 Answer")
        st.write(answer)

# --------------------------------------------------
# Document Upload Section
# --------------------------------------------------
st.divider()
st.subheader("📤 Upload & Index Document")

uploaded_file = st.file_uploader(
    "Upload a document",
    type=["pdf", "docx", "html"]
)

if uploaded_file is not None:
    if st.button("Upload & Index"):
        temp_file_path = f"temp_{uploaded_file.name}"

        try:
            with open(temp_file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            file_id = insert_document_record(uploaded_file.name)
            success = index_document_to_chroma(temp_file_path, file_id)

            if success:
                st.success(
                    f"File `{uploaded_file.name}` uploaded and indexed successfully."
                )
            else:
                delete_document_record(file_id)
                st.error("Failed to index document.")

        finally:
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)

# --------------------------------------------------
# List Documents Section
# --------------------------------------------------
st.divider()
st.subheader("📚 Indexed Documents")

documents = get_all_documents()

if documents:
    for doc in documents:
        col1, col2, col3 = st.columns([4, 3, 2])
        col1.write(doc.file_name)
        col2.write(doc.file_id)

        if col3.button("❌ Delete", key=doc.file_id):
            chroma_deleted = delete_doc_from_chroma(doc.file_id)

            if chroma_deleted:
                db_deleted = delete_document_record(doc.file_id)
                if db_deleted:
                    st.success(f"Deleted `{doc.file_name}`")
                    st.experimental_rerun()
                else:
                    st.error("Deleted from Chroma but DB deletion failed.")
            else:
                st.error("Failed to delete from Chroma.")
else:
    st.info("No documents indexed yet.")
