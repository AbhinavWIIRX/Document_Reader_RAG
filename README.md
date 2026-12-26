
# 📚 Multi-PDF Chatbot using RAG, LangChain & Hugging Face

An AI-powered PDF Question Answering application that allows users to upload multiple PDF documents and ask questions about their content.

The application uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from uploaded documents and generate answers using a Hugging Face language model.

## 🚀 Features

- Upload multiple PDF documents.
- Extract and split PDF text into chunks.
- Generate semantic embeddings using Sentence Transformers.
- Store and retrieve document chunks using ChromaDB.
- Ask questions across multiple uploaded PDFs.
- Generate answers using Qwen2.5-1.5B-Instruct.
- Display source PDF names and page numbers.
- Interactive Streamlit interface.

## 🛠️ Technology Stack

- Python
- Streamlit
- LangChain
- Hugging Face Transformers
- Qwen2.5-1.5B-Instruct
- Sentence Transformers
- ChromaDB
- PyTorch

## 🏗️ Project Structure

```text
Document_Reader_RAG/
│
├── app.py
├── rag_pipeline.py
├── llm_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Run Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Document_Reader_RAG
```

### 2. Create a virtual environment

```bash
python -m venv env
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\env\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

## 🤖 Language Model

The application uses:

`Qwen/Qwen2.5-1.5B-Instruct`

The model runs locally through Hugging Face Transformers.

## 📌 Project Status

Local application implemented and tested with multiple PDF documents.

Cloud deployment is planned.

## 👨‍💻 Author

Abhinav Kaushik

GitHub: https://github.com/AbhinavWIIRX
