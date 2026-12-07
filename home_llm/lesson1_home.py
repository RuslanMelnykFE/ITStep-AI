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


def get_llm(temp):
    return GoogleGenerativeAI(
        model = 'gemini-3.5-flash-lite',
        api_key = api_key,
        temperature = temp,
    )


# ====================================================================================================== #
# Прочитайте файл data\lesson9\return_policy.txt Та
# напишіть простий чат бот для відповідей на питання
# користувачів стосовно повернення товару. Діалог завершується
# коли користувач вводить порожній рядок.
# Передавайте усю історію спілкування у форматі:
# Instruction: ….
# Human: massage1
# AI: message2
# Human: massage3
# AI: message4
# Human: massage5
# AI:

def get_instructions():
    with open('../data/lesson9/return_policy.txt', 'r', encoding='utf-8') as f:
        rules = f.read()

    return f"""
        Ти адміністратор магазину. Давай відповіді на запитання тільки відповідно до правил повернення товару {rules}.
        Якщо відповіді у правилах не має відповідай, що така інформація не відноситься до порядку повернення товару.
        Відповідь має бути максимально короткою та точною.
    """


def start_task():
    human_messages = []
    ai_responses = []
    llm_admin = get_llm(0.7)
    instructions = get_instructions()


    while True:
        human_message = input('Задайте питання адміністратору магазину: ')

        if len(human_message) == 0:
            break

        history = ''

        for old_human_message, old_ai_response in zip(human_messages, ai_responses):
            history += f'\nHuman: {old_human_message} \nAI: {old_ai_response}'

        request = f"""
            {instructions}
            Історія спілкування: {history}
            Запитання покупця: {human_message}
        """

        response = llm_admin.invoke(request)
        print(response)

        human_messages.append(human_message)
        ai_responses.append(response)


start_task()