# створення агентів
# агент -- чат-бот(llm) + інструменти

from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
    trim_messages, BaseMessage
)

from utils import get_llm, get_agent, get_searcher

# ====================================================================================================== #

def work_agent(query, messages, agent):
    messages.append(HumanMessage(content=query))

    response = agent.invoke({'messages': messages})
    ai_content = response['messages'][-1].content
    messages.append(AIMessage(content=ai_content))

    print(ai_content[0]['text'])

    return messages

# ====================================================================================================== #

# ================================================TASKS================================================= #
# Завдання 1
# Напишіть чат бота, з інструментом по рекомендації ресторанів.
# Для цього скористайтесь
# GoogleSerperAPIWrapper(type="places")
# Інструмент повинен отримувати запит для пошуку та
# повертати таку інформацію про ресторани:
#  назва
#  посилання на сайт(якщо є)
#  рейтинг

@tool
def search_restaurant(query: str) -> str:
    """
    Шукає ресторан за запитом та повертає назву, посилання на сайт якщо воно є та його рейтинг
    :param query: Запит для пошуку ресторану
    :return: Інформація про ресторан
    """
    search = get_searcher('places')
    data = search.results(query)

    return data



def start_bot_restaurants():
    llm = get_llm(0.7)
    agent = get_agent(llm, [search_restaurant])

    messages = [
        SystemMessage("""
            Ти -- агент який шукає ресторани за запитом
            
            ###ПРАВИЛА###
            1. За запитом шукаєш ресторан.
            2. Повертаєш його назву, посилання на сайт ресторану якщо є та рейтинг ресторану
            
            ###ТВОЇ ІНСТРУМЕНТИ###
            * search_restaurant
        """)
    ]

    while True:
        user_query = input('Ваш запит:\n')

        if not user_query:
            break

        messages.append(HumanMessage(content=user_query))

        response = agent.invoke({'messages': messages})
        ai_content = response['messages'][-1].content
        messages.append(AIMessage(content=ai_content))

        print(ai_content[0]['text'])


start_bot_restaurants()








