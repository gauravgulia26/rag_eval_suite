import os

from deepeval.models import DeepEvalBaseLLM
from langchain_groq import ChatGroq
from pydantic import BaseModel


class GroqAsJudge(DeepEvalBaseLLM):
    def __init__(
        self,
        model_name: str = "openai/gpt-oss-120b",
        temperature: float = 0,
    ):
        self.model_name = model_name

        self.model = ChatGroq(
            model=model_name,
            temperature=temperature,
            api_key=os.getenv("GROQAPI_KEY"),
        )

    def load_model(self):
        return self.model

    def generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
    ):
        model = self.load_model()

        if schema:
            structured_model = model.with_structured_output(schema)
            return structured_model.invoke(prompt)

        return model.invoke(prompt).content

    async def a_generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
    ):
        model = self.load_model()

        if schema:
            structured_model = model.with_structured_output(schema)
            return await structured_model.ainvoke(prompt)

        response = await model.ainvoke(prompt)
        return response.content

    def get_model_name(self):
        return f"Groq/{self.model_name}"
