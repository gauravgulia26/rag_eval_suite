import os

from langchain_openai import ChatOpenAI


def get_openai_model(model_name: str = "gpt-4o-mini") -> ChatOpenAI:
    return ChatOpenAI(model=model_name, api_key=os.getenv("OPENAI_API_KEY"))
