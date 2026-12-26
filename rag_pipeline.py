import uuid
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate

from llm_model import load_llm
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from llm_model import load_llm


def load_pdf(pdf_path):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    return documents


def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


def create_embeddings():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    return embeddings


def create_vectorstore(chunks, embeddings):

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=f"pdf_{uuid.uuid4().hex[:12]}"
    )

    return vectorstore


if __name__ == "__main__":

    pdf_path = "sample.pdf"

    # Step 1: Load PDF
    documents = load_pdf(pdf_path)
    print("PDF loaded:", len(documents), "pages")

    # Step 2: Split documents
    chunks = split_documents(documents)
    print("Total chunks:", len(chunks))

    # Step 3: Create embeddings
    embeddings = create_embeddings()
    print("Embedding model loaded!")

    # Step 4: Create vector database
    vectorstore = create_vectorstore(chunks, embeddings)

    print("Vector database created successfully!")

    # Step 5: Test similarity search
    query = "How many pages does the sample PDF contain?"

    results = vectorstore.similarity_search(
        query,
        k=3
    )

    print("\nSearch results:")

    for i, result in enumerate(results):

        print(f"\nResult {i+1}:")
        print(result.page_content[:500])
        print("Metadata:", result.metadata)

'''
def create_qa_chain(vectorstore):

    llm = load_llm()

    prompt_template = """
    Use the following context to answer the question.
    If the answer is not available in the context,
    clearly say that you don't know based on the document.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )

    return qa_chain
'''

def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )



def create_qa_chain(vectorstore, llm=None):

    if llm is None:
       llm = load_llm()

    prompt = PromptTemplate.from_template(
        """<|im_start|>system
You are a PDF question-answering assistant.

Answer the user's question using ONLY the provided context.

Rules:
- Do not use your pretrained knowledge.
- Do not add facts that are absent from the context.
- If the context does not contain the answer, say:
"I could not find this information in the provided PDF."
- Keep answers concise and factual.

Context:
{context}
<|im_end|>
<|im_start|>user
{question}
<|im_end|>
<|im_start|>assistant
"""
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 2}
    )

    qa_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
    )

    return qa_chain
