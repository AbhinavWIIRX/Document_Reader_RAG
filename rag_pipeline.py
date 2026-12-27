
import uuid

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.runnables import RunnableLambda

from llm_model import load_llm, generate_answer


def load_pdf(pdf_path):
    loader = PyPDFLoader(pdf_path)
    return loader.load()


def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return text_splitter.split_documents(documents)


def create_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


def create_vectorstore(chunks, embeddings):
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=f"pdf_{uuid.uuid4().hex[:12]}"
    )


def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )


def rewrite_question(client, question, chat_history):

    if not chat_history:
        return question

    messages = [
        {
            "role": "system",
            "content": """
            Rewrite the latest user question as a standalone search query.

            Use the conversation history to resolve references
            such as it, that, they, and this.

            Preserve the original meaning.
            Do not answer the question.
            Return only the rewritten search query.

            If the question is already standalone, return it unchanged.
            """
        }
    ]

    for message in chat_history[-6:]:
        if message["role"] in ["user", "assistant"]:
            messages.append({
                "role": message["role"],
                "content": message["content"]
            })

    messages.append({
        "role": "user",
        "content": question
    })

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages,
        temperature=0,
        max_completion_tokens=100
    )

    return response.choices[0].message.content.strip()



def create_qa_chain(vectorstore, llm=None):

    if llm is None:
        llm = load_llm()

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )

    def answer_question(inputs):

        question = inputs["question"]
        chat_history = inputs.get("chat_history", [])

        # Step 1: Rewrite follow-up question
        search_query = rewrite_question(
            client=llm,
            question=question,
            chat_history=chat_history
        )

        # Step 2: Retrieve relevant PDF chunks
        docs = retriever.invoke(search_query)

        # Step 3: Prepare PDF context
        context = format_docs(docs)

        # Step 4: Generate final answer
        answer = generate_answer(
            client=llm,
            context=context,
            question=question,
            chat_history=chat_history
        )

        return answer

    return RunnableLambda(answer_question)
