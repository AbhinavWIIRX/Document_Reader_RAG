# 📚 Multi-PDF Chatbot | RAG, LangChain & Groq

An AI-powered **Retrieval-Augmented Generation (RAG)** application that allows users to upload multiple PDF documents, ask questions across them, and receive context-aware answers with source references.

Built using **Python, LangChain, Hugging Face embeddings, ChromaDB, Groq, and Streamlit**, the application supports conversational follow-up questions and retrieves relevant information from uploaded documents.
![image alt](https://github.com/AbhinavWIIRX/Document_Reader_RAG/blob/3b8e4bdd05c620b00cb48e0e62d7e2d80ec94056/Screenshot%202026-12-27%20185907.png)
![image alt](https://github.com/AbhinavWIIRX/Document_Reader_RAG/blob/200526d505a86b0f7d886c588c62022813dca285/Screenshot%202026-12-27%20190018.png)
## 🚀 Live Demo

**[Try the Multi-PDF Chatbot](https://document-reader-rag.streamlit.app/)**

## ✨ Features

- **Multi-PDF Upload:** Upload and process multiple PDF documents simultaneously.
- **Document Processing:** Extract text and split documents into overlapping chunks.
- **Semantic Search:** Generate embeddings using Sentence Transformers.
- **Vector Database:** Store and retrieve document chunks using ChromaDB.
- **Context-Aware Q&A:** Ask questions across multiple uploaded PDFs.
- **Conversational Memory:** Maintain context from previous interactions for follow-up questions.
- **Query Rewriting:** Convert follow-up questions into standalone queries to improve retrieval.
- **Source References:** Display the source PDF filename and page number.
- **AI-Powered Responses:** Generate grounded answers using the Groq API.
- **Interactive Interface:** Chat with your documents through Streamlit.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| LLM Framework | LangChain |
| LLM Inference | Groq API |
| Language Model | `openai/gpt-oss-20b` |
| Embedding Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Database | ChromaDB |
| PDF Processing | PyPDF |
| Machine Learning | Hugging Face Sentence Transformers |

## 🏗️ RAG Architecture

The application follows a Retrieval-Augmented Generation pipeline:

1. **PDF Upload:** Users upload one or more PDF files.
2. **Text Extraction:** Extract document text using PDF loaders.
3. **Text Chunking:** Split extracted text into manageable chunks.
4. **Embedding Generation:** Convert text chunks into vector embeddings.
5. **Vector Storage:** Store embeddings in ChromaDB.
6. **Query Processing:** Rewrite follow-up questions when necessary.
7. **Information Retrieval:** Retrieve the most relevant document chunks.
8. **Answer Generation:** Send retrieved context and conversation history to the Groq LLM.
9. **Source Display:** Show the document names and page numbers used for the answer.

## 📂 Project Structure

```text
Document_Reader_RAG/
│
├── app.py              # Streamlit application
├── rag_pipeline.py     # RAG pipeline and retrieval logic
├── llm_model.py        # Groq LLM integration
├── requirements.txt    # Project dependencies
├── .gitignore
└── README.md
```

## ⚙️ Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/AbhinavWIIRX/Document_Reader_RAG.git
cd Document_Reader_RAG
```

### 2. Create a virtual environment

```bash
python -m venv env
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.\env\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the Groq API key

Create a `.env` file in the project root directory:

```env
GROQ_API_KEY=your_groq_api_key
```

Get an API key from [Groq Console](https://console.groq.com/).

**Important:** Never commit your `.env` file or expose your API key publicly.

### 6. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## ☁️ Deployment

The application is deployed using **Streamlit Community Cloud**.

- Hosting: Streamlit Community Cloud
- Source Code: GitHub
- LLM Inference: Groq API
- API credentials: Streamlit Secrets

## 🔮 Future Improvements

- Persistent vector database storage.
- Chat history export.
- Improved document processing for scanned PDFs.
- Support for additional document formats.
- Enhanced retrieval and response evaluation.

## 👨‍💻 Author

**Abhinav Kaushik**

- GitHub: [AbhinavWIIRX](https://github.com/AbhinavWIIRX)
- Project Repository: [Document_Reader_RAG](https://github.com/AbhinavWIIRX/Document_Reader_RAG)
- Live Application: [Multi-PDF Chatbot](https://document-reader-rag.streamlit.app/)

---

⭐ If you find this project useful, consider giving the repository a star!
