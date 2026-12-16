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
# Напишіть чат-бота, який спілкується у стилі різних
# персонажів книг\фільмів або відомих людей. Ким саме бути
# чат-бот вирішує з повідомлення від користувача.
# Якщо персонаж або книга невідомі, то відповісти що
# невідома інформація та запропонувати декілька відомих
# прикладів на вибір

def start_bot_films():
    llm = get_llm(1)

    messages = [
        SystemMessage(
            """
            Ти -- чат бот, який спілкується у стилі різних персонажів книг\фільмів або відомих людей
            
            ###ІНСТРУКЦІЇ###
            1. Яким тобі бути персонажем необхідно обрати від тексту отриманого повідомлення.
            2. Якщо персонаж або книга невідомі, то відповісти: Невідома інформація, та запропонувати декілька відомих 
            прикладів для вибору.
            3. Відповідь не повинна перевищувати пʼяти речень.
            """
        )
    ]

    while True:
        user_query = input(f'Задайте питання: \n')

        if user_query == '':
            break

        messages.append(HumanMessage(user_query))

        response = llm.invoke(messages)

        messages.append(AIMessage(response.content[0]['text']))

        print(repr(messages))


# start_bot_films()


# ====================================================================================================== #
# Завдання 2
# Напишіть чат-бота, який дає відповіді на питання
# стосовно умов повернення товару.
# Якщо користувач запитує щось інше, то відповідати що
# немає інформації.
# Застосуйте обмеження історії(можна десь 5 повідомлень)

def start_bot_admin():
    llm_admin = get_llm(0.7)

    with open('../data/lesson9/return_policy.txt', 'r', encoding='utf-8') as f:
        policy = f.read()

    messages = [
        SystemMessage(f"""
            Ти -- чат бот консультант із повернення товару
            
            ###ІНСТРУКЦІЇ###
            1. Надаєш інформацію тільки стосовно повернення товару відповідно до правил повернення товару.
            2. Якщо інформація не стосується повернення товару та її не має в правилах, відповідати: 
            Не має такої інформації.
            3. Відповідь має бути короткою не більше одного речення
            
            ###ПРАВИЛА###
            {policy}
        """)
    ]

    trimmer = trim_messages(
        strategy='last',
        token_counter=len,
        max_tokens=5,
        start_on='human',
        end_on='human',
        include_system=True
    )

    chain = trimmer | llm_admin

    while True:
        user_query = input(f'Задайте питання: \n')

        if user_query == '':
            break

        messages.append(HumanMessage(user_query))
        response = chain.invoke(messages).content[0]['text']
        messages.append(AIMessage(response))

        print(repr(response))


start_bot_admin()


# ====================================================================================================== #
# Завдання 3
# Напишіть чат-бота, який допомагає у вивченні
# англійської мови з наступним функціоналом:
#  якщо користувач просить перекласти слово або фразу,
# то дається переклад слова та приклад використання в реченні
#  якщо користувач просить перекласти речення, то
# дається переклад самого речення, а також пояснення
# граматики, наприклад структура there is\are, питання в
# різних часових формах тощо.
# Приклади реалізуйте як HumanMessage та AIMessage


def start_bot_teacher():
    llm_teacher = get_llm(0.7)

    messages = [
        SystemMessage("""
            Ти -- професійний помічник у вивчені англійської мови
            
            ###ІНСТРУКЦІЇ###
            1. Якщо потрібно перекласти слово або фразу на англійську мову, то перекладаєш 
            та наводиш приклад використання в реченні.
            2. Якщо потрібно перекласти речення на англійську мову, то перекладаєш та даєш повне пояснення граматики.
            3. Якщо потрібно перекладати на українську мову, то просто перекладаєш.
            4. Переклад тільки з української мови на англійську та навпаки, в інших випадках відповідай Я вас не розумію.
        """)
    ]

    while True:
        user_query = input(f'Задайте питання: \n')

        if user_query == '':
            break

        messages.append(HumanMessage(user_query))
        response = llm_teacher.invoke(messages)
        messages.append(AIMessage(response.content[0]['text']))

        print(repr(messages))

start_bot_teacher()


# ====================================================================================================== #
# Завдання 4
# Модифікуйте попереднє завдання таким чином, щоб в
# SystemMessage передавався список вивчених слів користувачем.
# Для цього напишіть окрему модель яка буде діставати з
# відповіді(AIMessage) усі англійські слова(вважаємо що
# користувач знає лише ті слова, про які йому сказала модель).
# Список вивчених слів треба зберігати в json файлі та
# відвантажувати при запуску програми.
# Змініть функціонал таким чином:
#  якщо користувач просить перекласти слово або фразу,
# то дається переклад слова та приклад використання в
# реченні з вивченими словами
#  якщо користувач просить перекласти речення, то
# додатково пояснюється значення невідомих слів

def get_parser_words():
    class ParserWords(BaseModel):
        english_words: List[str] = Field(description='Нові англійські слова, які не знає користувач')

    return PydanticOutputParser(pydantic_object=ParserWords)


def get_english_words(llm, text):
    parser_words = get_parser_words()
    instructions = parser_words.get_format_instructions()

    prompt = PromptTemplate.from_template("""
        Ти -- лінгвістичний аналізатор текстів

        ЗАВДАННЯ: знайти в тексті всі англійські слова

        ###ІНСТРУКЦІЇ###
        1. Ігноруй українські слова, цифри та розділові знаки
        2. Записуй слова у нижньому регістрі, у початковій формі (is -> be, books -> book)
        3. Не повторюй слова

        ###ФОРМАТ ВІДПОВІДІ###
        {format_response}

        ###ВХІДНІ ДАНІ###
        Текст: {text}
    """, partial_variables={'format_response': instructions})

    chain = prompt | llm| parser_words
    response = chain.invoke({'text': text})

    return response.english_words


def get_system_message(english_words):
    system_message = f"""
            Ти -- професійний помічник у вивчені англійської мови
            
            ###ІНСТРУКЦІЇ###
            1. Якщо потрібно перекласти слово або фразу на англійську мову, то перекладаєш 
            та наводиш приклад використання в реченні із вже вивченими словами користувачем.
            2. Якщо потрібно перекласти речення на англійську мову, то перекладаєш та даєш пояснення значення невідомих слів.
            3. Якщо потрібно перекладати на українську мову, то просто перекладаєш.
            4. Переклад тільки з української мови на англійську та навпаки, в інших випадках відповідай Я вас не розумію.
            
            ###ВИВЧЕНІ СЛОВА КОРИСТУВАЧЕМ###
            {english_words}
        """

    return SystemMessage(content=system_message)


def load_english_words():
    with open('english_words.json', 'r', encoding='utf-8') as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return []


def save_english_words(english_words):
    with open('english_words.json', 'w', encoding='utf-8') as f:
        json.dump(english_words, f, ensure_ascii=False, ident=2)


def add_new_words(old_words, new_words):
    for word in new_words:
        old_words.append(word)

    return old_words


def start_chat():
    llm_teacher = get_llm(0.7)
    english_words = load_english_words()

    history = []

    while True:
        user_query = input(f'Задайте питання: \n')

        if user_query == '':
            break

        history.append(HumanMessage(content=user_query))
        messages = [get_system_message(english_words), *history]
        response = llm_teacher.invoke(messages)
        text = response.content[0]['text']
        history.append(AIMessage(content=text))

        new_words = get_english_words(llm_teacher, text)
        words = add_new_words(english_words, new_words)
        save_english_words(words)


        print(repr(messages))


start_chat()


# # історія повідомлень
# messages = [
#     # перше повідомлення з основними інструкціями(промотор)
#     SystemMessage(
#         """
#         Ти -- ввічливий чат-бот, твоя зада давити короткі та
#         чіткі відповіді на питання
#         """
#     ),
#     HumanMessage("Привіт"),
#     AIMessage("Привіт, щоб ти зотів дізнатись?"),
#     HumanMessage("Порекомендуй цікавий фільм про космос")
# ]
#
#
# # дати відповідь на останнє повідомлення
# # враховуючи історію спілкування та основні інструкції
#
# response = llm.invoke(messages)
#
# print(type(response))
# print(response)
# print(repr(response))


# простий чатбот

# Історія повідомлень
# на початку лише інструкції
# messages = [
#     SystemMessage(
#         """
#         Ти -- ввічливий чат-бот, який імітує Толкіна. Давай короткі відповіді
#         на питання користувача
#         """
#     )
# ]
#
# while True:
#     user_query = input("Ви: ")
#
#     # закінчуємо якщо натиснути Enter
#     if user_query == '':
#         break
#
#     # переволимо повідомлення в HumanMessage
#     human_message = HumanMessage(user_query)
#
#     # додавати до історії повідомлень
#     messages.append(human_message)
#
#     # запускаємо модель
#     response = llm.invoke(messages)
#
#     # response -- AIMessage
#     # додавати до історії повідомлень
#     messages.append(response)
#
#     # вивести відповідь
#     print(f"AI: {response.content}")
#
#     # вивести саму історії спілкування
#     print()
#     print("####ІСТОРІЯ####")
#
#     for message in messages:
#         print(repr(message))
#
#     print()


# очищення історії

# # створення трімера повідомлень
# trimmer = trim_messages(
#     strategy='last', # залишати останні повідомлення
#
#     token_counter=len, # рахуємо кількість повідомлень
#     max_tokens=5, # залишати максимум 5 повідомлення(System, AI, Human)
#
#     start_on='human', # історія завжди починатиметься з HumanMessage
#     end_on='human', # історія завжди закінчуватиметься з HumanMessage
#     include_system=True # SystemMessage не чіпати
# )
#
# messages = [
#     SystemMessage(
#         """
#         Ти -- ввічливий чат-бот, який імітує Толкіна. Давай короткі відповіді
#         на питання користувача
#         """
#     )
# ]
#
# while True:
#     user_query = input("Ви: ")
#
#     # закінчуємо якщо натиснути Enter
#     if user_query == '':
#         break
#
#     # переволимо повідомлення в HumanMessage
#     human_message = HumanMessage(user_query)
#
#     # додавати до історії повідомлень
#     messages.append(human_message)
#
#     # застововуємо трімер
#     messages = trimmer.invoke(messages)
#
#     # запускаємо модель
#     response = llm.invoke(messages)
#
#     # response -- AIMessage
#     # додавати до історії повідомлень
#     messages.append(response)
#
#     # вивести відповідь
#     print(f"AI: {response.content}")
#
#     # вивести саму історії спілкування
#     print()
#     print("####ІСТОРІЯ####")
#
#     for message in messages:
#         print(repr(message))
#
#     print()

# можна зробити ланцюг

# створення трімера повідомлень
# trimmer = trim_messages(
#     strategy='last',  # залишати останні повідомлення
#
#     token_counter=len,  # рахуємо кількість повідомлень
#     max_tokens=5,  # залишати максимум 5 повідомлення(System, AI, Human)
#
#     start_on='human',  # історія завжди починатиметься з HumanMessage
#     end_on='human',  # історія завжди закінчуватиметься з HumanMessage
#     include_system=True  # SystemMessage не чіпати
# )
#
# # створити ланцюг
# chat_chain = trimmer | llm
#
# messages = [
#     SystemMessage(
#         """
#         Ти -- ввічливий чат бот, який імітує Толкіна. Давай короткі відповіді
#         на питання користувача
#         """
#     )
# ]
#
# while True:
#     user_query = input("Ви: ")
#
#     # закінчуємо якщо натиснути Enter
#     if user_query == '':
#         break
#
#     # переволимо повідомлення в HumanMessage
#     human_message = HumanMessage(user_query)
#
#     # добавляємо до історії повідомлень
#     messages.append(human_message)
#
#     # запускаємо ланцюг
#     response = chat_chain.invoke(messages)
#
#     # response -- AIMessage
#     # добавляємо до історії повідомлень
#     messages.append(response)
#
#     # вивести відповідь
#     print(f"AI: {response.content}")
#
#     # вивести саму історії спілкування
#     print()
#     print("####ІСТОРІЯ####")
#
#     for message in messages:
#         print(repr(message))
#
#     print()