
import os
import streamlit as st

from groq import Groq
from dotenv import load_dotenv

load_dotenv()


def load_llm():

    api_key = None

    # First check Streamlit Cloud Secrets
    try:
        api_key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        pass

    # Otherwise use local .env
    if not api_key:
        api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is not configured.")

    return Groq(api_key=api_key)


def generate_answer(client, context, question):

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": """
                You are a PDF question-answering assistant.
                Answer using ONLY the provided context.
                Do not use outside knowledge.
                If the answer is not in the context, say:
                I could not find this information in the provided PDF.
                Keep answers concise and factual.
                """
            },
            {
                "role": "user",
                "content": f"""
                Context:
                {context}

                Question:
                {question}
                """
            }
        ],
        temperature=0,
        max_completion_tokens=256
    )

    return response.choices[0].message.content


def generate_answer(client, context, question):

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": """
                You are a PDF question-answering assistant.

                Answer using ONLY the provided context.
                Do not use outside knowledge.
                If the answer is not in the context, say:
                I could not find this information in the provided PDF.

                Keep answers concise and factual.
                """
            },
            {
                "role": "user",
                "content": f"""
                Context:
                {context}

                Question:
                {question}
                """
            }
        ],
        temperature=0,
        max_completion_tokens=256
    )

    return response.choices[0].message.content
