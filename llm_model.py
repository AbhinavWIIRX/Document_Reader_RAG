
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



def generate_answer(client, context, question, chat_history=None):

    system_prompt = """
    You are an intelligent PDF question-answering assistant.

    Instructions:
    1. Answer using only the provided PDF context.
    2. Never invent facts or fabricate information.
    3. If information is unavailable, say:
       "I could not find this information in the provided PDF."
    4. Follow the user's requested answer length.
    5. Explain technical terms in simple language when requested.
    6. Understand follow-up questions using conversation history.
    7. Resolve words like "it", "that", and "they" using previous messages.
    8. Avoid unnecessary repetition.
    9. Keep answers clear, accurate and factual.
    """

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    # Add recent conversation history
    if chat_history:
        for message in chat_history[-6:]:
            if message["role"] in ["user", "assistant"]:
                messages.append({
                    "role": message["role"],
                    "content": message["content"]
                })

    # Add current question and retrieved PDF context
    messages.append({
        "role": "user",
        "content": f"""
        PDF CONTEXT:
        {context}

        CURRENT QUESTION:
        {question}

        Answer based on the PDF context and conversation history.
        """
    })

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages,
        temperature=0,
        max_completion_tokens=512
    )

    return response.choices[0].message.content.strip()
