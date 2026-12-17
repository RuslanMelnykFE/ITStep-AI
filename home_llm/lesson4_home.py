import os
import dotenv
import json

from typing import List
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
    trim_messages, BaseMessage
)


# ====================================================================================================== #

def get_llm(temp: float | int) -> ChatGoogleGenerativeAI:
    dotenv.load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")

    return ChatGoogleGenerativeAI(
        model='gemini-3.5-flash-lite',
        api_key=api_key,
        temperature=temp
    )

# ====================================================================================================== #
# Завдання 1
# Напишіть чат модель яка підсумовує всю розмову в
# декілька речень. Вкажіть щоб модель зберігала якомога
# більше деталей.
# Використайте цю модель для простого чат бота який
# замість trim_massages використовує модель з підсумуванням.
# Підсумовуйте повідомлення, коли їх більше 4.
# Старі повідомлення треба видалити
# НЕ ВИДАЛЯТИ SystemMessage та не використовувати
# його для підсумування

def get_system_message():
    content = """
        Ти -- звичайний вічливий співрозмовник
        
        ###ПРАВИЛА###
        1. Відповідь давай коротку не більше одного речення.
        2. Пиши від третьої особи мовою розмови
    """

    return SystemMessage(content=content)


def get_conversation_parser():
    class ConversationParser(BaseModel):
        sum_conversation: str = Field('Підсумована розмова')

    return PydanticOutputParser(pydantic_object=ConversationParser)


def get_sum_conversations(llm, messages):
    sum_conversation = get_conversation_parser()
    instructions = sum_conversation.get_format_instructions()

    prompt = PromptTemplate.from_template("""
        Ти -- професійний підсумовувач розмов
        
        ЗАВДАННЯ: підсумувати розмову користувача та чат-бота
        
        ###ПРАВИЛА###
        1. Відповідь давай коротку не більше одного речення.
        2. При підсумовуванні розмови необхідно зберігати якомога більше деталей.
        3. Пиши від третьої особи, мовою розмови
        
        ###ФОРМАТ ВІДПОВІДІ###
        {format_response}
        
        ###ВХІДНІ ДАНІ###
        {messages}
    """, partial_variables={'format_response': instructions})

    summary_chain = prompt | llm | sum_conversation
    response = summary_chain.invoke({'messages':messages})

    return response.sum_conversation


def summarize_messages(llm, messages):
    system_message = [message for message in messages if isinstance(message, SystemMessage)]
    remaining_messages = [message for message in messages if not isinstance(message, SystemMessage)]

    sum_conversations = get_sum_conversations(llm, remaining_messages)

    return [system_message, HumanMessage(content=sum_conversations)]


def start_bot():
    MAX_MESSAGES = 4
    llm = get_llm(1.5)
    system_message = get_system_message()
    messages = [system_message]

    while True:
        user_query = input('Задайте питання: \n').strip()

        if not user_query:
            break

        history_size = sum(1 for message in messages if not isinstance(message, SystemMessage))

        if history_size > MAX_MESSAGES:
            messages = summarize_messages(llm, messages)

        messages.append(HumanMessage(content=user_query))
        response = llm.invoke(messages)
        content = response.content[0]['text']
        messages.append(AIMessage(content=content))

        print(f'Відповідь: \n{content}')


start_bot()