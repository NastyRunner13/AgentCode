import os
from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq

def get_groq_llm(model_name: str):

    llm = ChatGroq(
        model = model_name,
        temperature=0
    )

    return llm

llm = get_groq_llm("openai/gpt-oss-120b")


response = llm.invoke("What is the capital of France?")

print(response)

