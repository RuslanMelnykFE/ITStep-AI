import os
import dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain.agents import create_agent

dotenv.load_dotenv()


def get_llm(temp: float | int) -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GEMINI_API_KEY")

    return ChatGoogleGenerativeAI(
        model='gemini-3.5-flash-lite',
        api_key=api_key,
        temperature=temp
    )


def get_agent(llm, tools):
    return create_agent(
        model=llm,
        tools=tools
    )


def get_searcher(type_value: str = 'search'):
    serper_api_key = os.getenv("SERPER_API_KEY")

    return GoogleSerperAPIWrapper(serper_api_key=serper_api_key, type=type_value)