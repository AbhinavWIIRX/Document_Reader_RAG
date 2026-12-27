
import os
import tempfile
import streamlit as st

from rag_pipeline import (
    load_pdf,
    split_documents,
    create_embeddings,
    create_vectorstore,
    create_qa_chain
)





# Page configuration
st.set_page_config(
    page_title="PDF Chatbot",
    page_icon="📚",
    layout="wide"
)


# Cache models to avoid repeated loading
@st.cache_resource
def get_embeddings():
    return create_embeddings()




# Session state
if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []


# Application title
st.title("📚 Multiple PDF Chatbot")
st.write("Upload multiple PDF documents and ask questions about their content.")


# Sidebar
with st.sidebar:
    st.header("Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    process_button = st.button(
        "Process PDFs",
        type="primary",
        disabled=not uploaded_files,
        use_container_width=True
    )

    if process_button:

        all_documents = []
        processed_names = []

        with st.spinner("Reading your PDF documents..."):

            for uploaded_file in uploaded_files:

                temp_path = None

                try:
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as temp_file:

                        temp_file.write(uploaded_file.getvalue())
                        temp_path = temp_file.name

                    documents = load_pdf(temp_path)

                    # Preserve original filename in metadata
                    for document in documents:
                        document.metadata["source"] = uploaded_file.name

                    all_documents.extend(documents)
                    processed_names.append(uploaded_file.name)

                except Exception as e:
                    st.error(
                        f"Could not process {uploaded_file.name}: {e}"
                    )

                finally:
                    if temp_path and os.path.exists(temp_path):
                        os.remove(temp_path)

            if all_documents:

                with st.spinner("Splitting documents..."):
                    chunks = split_documents(all_documents)

                with st.spinner("Creating embeddings and vector database..."):
                    embeddings = get_embeddings()
                    vectorstore = create_vectorstore(chunks, embeddings)

                    # Store retriever separately for source documents
                    st.session_state.retriever = vectorstore.as_retriever(
                        search_kwargs={"k": 4}
                    )

                with st.spinner("Connecting to Groq and preparing chatbot..."):
                        qa_chain = create_qa_chain(vectorstore)
                st.session_state.qa_chain = qa_chain
                st.session_state.chat_history = []
                st.session_state.processed_files = processed_names

                st.success(f"Successfully processed {len(processed_names)} PDF(s)!")

# Display processed documents
if st.session_state.processed_files:

    st.subheader("Processed Documents")

    for filename in st.session_state.processed_files:
        st.write(f"📄 {filename}")


# Chat interface

# Chat interface
st.divider()
st.subheader("Chat with your PDFs")

if st.session_state.qa_chain is None:

    st.info("Upload one or more PDFs and click Process PDFs to start chatting.")

else:

    # Display previous messages
    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if "sources" in message:
                with st.expander("View Sources"):
                    for source in message["sources"]:
                        st.write(source)

    # User input
    question = st.chat_input("Ask a question about your PDFs...")

    if question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching documents and generating answer..."):

                try:
                    # Get previous conversation (exclude the current question)
                    previous_history = st.session_state.chat_history[:-1]

                    # Generate answer using PDF context and conversation history
                    answer = st.session_state.qa_chain.invoke({
                        "question": question,
                        "chat_history": previous_history
                    })

                    source_docs = st.session_state.retriever.invoke(question)

                    sources = []

                    for doc in source_docs:
                        filename = doc.metadata.get("source", "Unknown PDF")
                        page = doc.metadata.get("page", "Unknown")

                        if isinstance(page, int):
                            page += 1

                        source = f"PDF: {filename} | Page: {page}"

                        if source not in sources:
                            sources.append(source)

                    st.markdown(answer)

                    if sources:
                        with st.expander("View Sources"):
                            for source in sources:
                                st.write(f"📄 {source}")

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as e:
                    st.error(f"An error occurred: {e}")