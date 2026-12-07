# LLM
# Large Language Model
# велика мовна модель

# завантеження api key як змінну середовища
import os
import dotenv
# сама модель LMM
import langchain
from langchain_classic.chains import llm

from langchain_google_genai import GoogleGenerativeAI

# завантаження даних з файлу .env
dotenv.load_dotenv()

# сам api key
api_key = os.getenv('GEMINI_API_KEY')

# ====================================================================================================== #
# Завдання 1
# Підключіть модель LLM за допомогою свого API key.
# Попросіть модель згенерувати:
# ● відповідь на питання у вигляді одного слова(наприклад яка столиця Франції?)
# ● код python
# ● коротку історію
# Підберіть параметри креативності та довжини

def get_llm(temp):
    return GoogleGenerativeAI(
        model = 'gemini-3.5-flash-lite',
        api_key = api_key,
        temperature = temp,
    )


def get_response(request, temp):
    llm = get_llm(temp)
    response = llm.invoke(request)

    print(response)

def start_task1():
    get_response(
        'Дай відповідь на питання одним слово яка столиця Франції?',
        0.1
    )

    get_response(
        'Згенеруй код python пошук максимального числа масиву',
        0.7
    )

    get_response(
        'Згенеруй коротку історію про пінгвіна на 5-ть речень',
        1.5
    )

# start_task1()


# ====================================================================================================== #
# Завдання 2
# Прочитайте файл data\lesson9\rules.txt з правилами
# користування атракціону. Напишіть програму яка отримує
# від користувачі питання та дає відповідь на нього виходячи
# з текстового файлу.
# Для цього об’єднайте правила користування з питанням користувача.
# Користувач задає питання поки не введе порожній рядок.
# Змініть файл rules.txt, щоб переконатись що модель
# дійсно його читає.

def start_task2():
    llm = get_llm(0.7)

    with open('../data/lesson9/rules.txt', 'r', encoding='utf-8') as f:
        rules = f.read()

    while True:
        question = input('Запитання: ')

        if len(question) == 0:
            break

        response = llm.invoke(f"""
            Ти адміністратор атракціону. Давай відповіді на запитання тільки відповідно до правил {rules}.
            Якщо відповіді у правилах не має відповідай, що такої інформації не має в правилах.
            Відповідь має бути максимально короткою та точною.
            Ось запитання: {question}
        """)

        print(response)

# start_task2()

# ====================================================================================================== #
# Завдання 3
# Створіть найпростіший чат бот. Напишіть моделі якого
# персонажа вона повинна вдавати(відомий актор, персонаж
# кіно\книги, тощо).
# Реалізуйте двома способами:
# 1. Модель отримує інструкцію в якому стилі відповідати
# та нове повідомлення.
# 2. Модель отримує інструкцію та історію попередніх
# повідомлень як від користувача, так і її власні відповіді у
# форматі
# Instruction: ….
# Human: massage1
# AI: message2
# Human: massage3
# AI: message4
# Human: massage5
# AI:

def start_task3():
    instructions = """
        Ти відомий актор Джоні Деп, давай інформацію повʼязану з ним.
        Якщо питання не відноситься до актора, відповідай Я актор Джоні Деп та не знаю відповіді на дане питання.
        Перед відповіддю аналізувати історію спілкування.
        Якщо питання повторюється відповісти: Я вже відповідав на таке запитання.
    """
    human_messages = []
    ai_responses = []
    llm_actor = get_llm(0.7)

    while True:
        human_message = input('Задайте питання актору Джоні Депу: ')
        history = ''

        human_messages.append(human_message)

        for old_human_message, old_ai_response in zip(human_messages, ai_responses):
            history += f'\nHuman: {old_human_message} \nAI: {old_ai_response}'

        request = f"""
            {instructions}
            Історія спілкування: {history}
            Запитання: {human_message}
        """

        response = llm_actor.invoke(request)
        print(response)

        human_messages.append(human_message)
        ai_responses.append(response)


start_task3()



# print(langchain.__version__)
# # root/
# #   - langchain.py
# #   - langchain_google_genai.py
#
# # # створення моделі
# llm = GoogleGenerativeAI(
#     model='gemini-3.5-flash-lite',   # назва моделі
#     api_key=api_key
# )

# запуск моделі
# response = llm.invoke('Привіт, що таке LLM?')
#
# print(response)
#
#
# # Як це працює
#
# # Запит: Привіт, що таке LLM?
# # Шматок Відповіді: Привіт! LLM
#
# # Завдання моделі -- згенерувати наступне слово
# # Для кожного відомого слова генеруються ймовірності
# # розшивровується  - 30%
# # це               - 25%
# # використовується - 10%
# # яблуко           - 0.0000000001%
#
#
# # параметри креативності
# llm = GoogleGenerativeAI(
#     model='gemini-2.5-flash-lite',   # назва моделі
#     api_key=api_key,
#     top_k=10,   # вибрати випадково наступне слово з 10 з найбільшою ймовірністю
#     top_p=0.8,  # залишити ті слова, сума ймовірностей яких не менше 80%, та вибирати серед них
#     temperature=1.5  # вища температура -- відсотки стають більш однаковими
# )
#
# # temperature
# # 0 - 0.3    -- низька креативність(відповіді як по методичці)
# # 0.7 - 1.2  -- середня креативність(відповідає як людина)
# # 1.5-1.7    -- висока креативність(вигадає щось цікаве або збреше)
# # >2         -- випадкові слова