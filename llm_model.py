
from langchain_huggingface import HuggingFacePipeline

def load_llm():

    llm = HuggingFacePipeline.from_model_id(
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        task="text-generation",
        device=-1,
        pipeline_kwargs={
            "max_new_tokens": 96,
            "do_sample": False,
            "return_full_text": False
        }
    )

    return llm


if __name__ == "__main__":

    llm = load_llm()

    response = llm.invoke(
        "What is the purpose of a PDF chatbot?"
    )

    print("\nGenerated Answer:\n")
    print(response)

