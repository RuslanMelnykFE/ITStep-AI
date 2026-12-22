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
# Напишіть функцію яка перевіряє складність паролю:
#  кількість символів(>8)
#  наявність хоча б однієї літери\цифри\спеціального символу
#  наявність літер в різних регістрах
# Функція повертає тест з описом паролю (що добре, а що погано)
# На основі цієї функції створіть агента.
def min_len_message(password: str) -> str:
    MIN_PASS_LENGTH = 8

    if len(password) < MIN_PASS_LENGTH:
        return 'Довжина паролю має бути не менше 8 символів'

    return 'Довжина паролю відповідає вимогам'


def has_letter_message(password: str) -> str:
    has_letter = any(char.isalpha() for char in password)

    if not has_letter:
        return 'Пароль має містити хоча б одну літеру'

    return 'Пароль містить мінімум одну літеру'


def has_digit_message(password: str) -> str:
    has_digit = any(char.isdigit() for char in password)

    if not has_digit:
        return 'Пароль має містити хоча б одну цифру'

    return 'Пароль містить мінімум одну цифру'


def has_char_message(password: str) -> str:
    SPECAIL_CHARS = '!@#$%'
    has_special_char = any(char in SPECAIL_CHARS for char in password)

    if not has_special_char:
        return f'Пароль має містити хоча б один символ {SPECAIL_CHARS}'

    return 'Пароль містить мінімум одну цифру'

def has_mixed_case_message(password: str) -> str:
    has_uppercase = any(char.isupper() for char in password)
    has_lower = any(char.islower() for char in password)

    if has_uppercase and has_lower:
        return 'Пароль містить літери в різних регістрах'

    return 'Пароль має містити літери в різних регістрах'


def get_password_status(validation_status: dict) -> str:
    password_status = ''

    for status in validation_status.values():
        password_status += f'\n{status}'

    return password_status


@tool
def check_password(password: str) -> str:
    """
    :param password: Пароль, який необхідно перевірити
    :return: Результат перевірки
    """
    print("Перевірка стійкості")

    validation_status = {
        'min_len': min_len_message(password),
        'has_letter': has_letter_message(password),
        'has_digit': has_digit_message(password),
        'has_char': has_char_message(password),
        'has_mixed_case': has_mixed_case_message(password),
    }

    return get_password_status(validation_status)


def start_agent_password():
    llm_password = get_llm(0.7)
    agent_password = get_agent(llm_password, [check_password])

    messages = [
        SystemMessage(content="""
            Ти -- агент який перевіряє складність паролів
            
            ЗАВДАННЯ: перевірити складність паролю та надати звіт про результати перевірки використовуючи
            інструмент перевірки
            
            ###ТВОЇ ІНСТРУМЕНТИ###
            * check_password
        """)
    ]

    while True:
        user_query = input('Ваш запит: \n')

        if not user_query:
            break

        messages = work_agent(user_query, messages, agent_password)


# start_agent_password()


# Завдання 2
# Напишіть модель показує останні новини про певну
# людину. Якщо користувач вводить не ім’я людини, то вивести
# повідомлення «немає відповідної інформації»
# Скористайтесь DuckDuckGoSearchRun


@tool
def search_person_news(name: str) -> str:
    """
    :param name: Імʼя людини про яку потрібно знайти новини
    :return: Новини про необхідну людину
    """
    print('Шукаю новини...')

    searcher = get_searcher()
    news = searcher.results(f'Останні новини про {name}')

    return news


def start_news_agent():
    news_llm = get_llm(0.7)
    news_agent = get_agent(news_llm, [search_person_news])

    messages = [
        SystemMessage(""""
            Ти -- агент який шукає новини про людину
            
            ЗАВДАННЯ: отримавши імʼя людини знайди останні новини про неї
            
            ###ПРАВИЛА###
            Якщо отримано не імʼя людини вивести повідомлення: немає відповідної інформації 
            
            ###ТВОЇ ІНСТРУМЕНТИ###
            * check_password 
        """)
    ]

    while True:
        user_query = input('Ваш запит: \n')

        if not user_query:
            break

        messages = work_agent(user_query, messages, news_agent)


# start_news_agent()


# Завдання 3
# Напишіть модель яка конвертує одну валюту в іншу за
# нинішнім курсом. Для цього напишіть функції, яка отримує
# номінал та курс і робить конвертацію.
# Реалізуйте 2 ланцюга:
#  перший отримує назви валют та шукає курс в інтернеті
#  другий отримує номінал та курс і застосовує функцію ковертації

@tool
def search_exchange_rate(currency_from: str, currency_to: str) -> str:
    """
    Шукає інформацію в інтернеті про актуальний курс валют

    :param currency_from: Валюта, яку обмінюють (назва або код)
    :param currency_to: Валюта, на яку обмінюють (назва або код)
    :return: Результат пошуку курсу валют
    """

    print('***Пошук курсу валют***')
    searcher = get_searcher()
    result = searcher.results(f'Знайди курс {currency_from} до {currency_to} на сьогоднішній день')

    return result


def get_parser_exchange_rate():
    class ParserExchangeRate(BaseModel):
        exchange_rate: float | int = Field(description='Знайдений курс валют')

    return PydanticOutputParser(pydantic_object=ParserExchangeRate)


def agent_input(prompt_value):
    """PromptValue -> вхід агента {'messages': [...]}"""
    return {'messages': prompt_value.to_messages()}


def last_message(agent_output):
    """Вихід агента {'messages': [...]} -> остання відповідь (AIMessage)"""
    return agent_output['messages'][-1]


def get_exchange_rate(llm, data_query):
    agent_search = get_agent(llm, [search_exchange_rate])
    parser = get_parser_exchange_rate()
    instructions = parser.get_format_instructions()

    prompt = PromptTemplate.from_template("""
        Ти - чат бот, який шукає курс заданих валют
        
        ЗАВДАННЯ: знайти курс заданих валют

        ###ФОРМАТ ВІДПОВІДІ###
        {format_response}

        ###ВХІДНІ ДАНІ###
        Назва валюти, яку обмінюють: {currency_from}.
        Назва валюти, на яку обмінюють: {currency_to}.
        
        ###ТВОЇ ІНСТРУМЕНТИ###
        *search_exchange_rate
    """, partial_variables={'format_response': instructions})

    chain_search = (prompt
                    | RunnableLambda(agent_input)
                    | agent_search
                    | RunnableLambda(last_message)
                    | parser)
    results = chain_search.invoke(data_query)

    return results.exchange_rate


@tool
def convert_currency(exchange_rate: float, amount: float | int) -> float:
    """
    Здійснює конвертацію валюти відповідно до курсу валют

    :param exchange_rate: Курс валюти
    :param amount: Номінал валюти, яку обмінюють
    :return: Кількість валюти на яку обміняли
    """

    print('***Конвертація валюти***')

    return round(exchange_rate * amount, 2)


def get_currency_amount(llm, messages):
    convert_agent = get_agent(llm, [convert_currency])
    response = convert_agent.invoke({'messages': messages})
    ai_content = response['messages'][-1].content

    return ai_content


def start_bot_currency_exchange():
    llm_exchange = get_llm(0)

    messages = [
        SystemMessage(""""
            Ти -- агент обміну валют
            
            ЗАВДАННЯ: конвертувати необхідну кількість валюти використовуючи наданий інструмент
            
            ###ТВОЇ ІНСТРУМЕНТИ###
            * convert_currency
        """)
    ]

    while True:
        currency_from = input('Введіть назву валюти, яку хочете обміняти:\n')
        currency_to = input('Введіть назву валюти, на яку хочете обміняти:\n')

        if not currency_from and not currency_to:
            break

        messages.append(HumanMessage(
            content=f'Назва валюти, яку обмінюють: {currency_from}'))
        messages.append(HumanMessage(
            content=f'Назва валюти, на яку обмінюють: {currency_to}'))

        data_query = {
            'currency_from': currency_from,
            'currency_to': currency_to,
        }

        exchange_rate = float(get_exchange_rate(llm_exchange, data_query))

        messages.append(AIMessage(
            content=f'Курс валюти {currency_from} до {currency_to} - {exchange_rate}'))

        print(f'КУРС ВАЛЮТ - {exchange_rate}')

        amount = float(input('Введіть кількість валюти яку хочете обміняти:\n'))

        if not amount:
            break

        messages.append(HumanMessage(
            content=f'Кількість валюти {currency_from} яку необхідно обміняти на {currency_to}: {amount}'))

        result = get_currency_amount(llm_exchange, messages)

        messages.append(AIMessage(content=result))

        print(result)


# start_bot_currency_exchange()


# Завдання 4
# Напишіть модель яка рекомендує міста для проведення
# вихідних. Користувач вводить назву країни та стиль
# відпочинку.
# Перший агент шукає популярні міста для відпочинку в
# потрібному стилі.
# Другий агент перевіряє погоду в цих містах та відсіює
# невдалі варіанти
# Третій агент виводить кожне місто що залишилось, та
# причину чому його варто відвідати(коротко)

@tool
def search_cities(country: str) -> str:
    """
    Шукає 20 найпопулярніших за рейтингом в країні міст для відпочинку

    :param country: Країна де не обхідно знайти міста
    :return: Перелік міст
    """

    print('***Пошук міст***')
    searcher = get_searcher()
    result = searcher.results(
        f'Знайди 20 найпопулярніших за рейтингом міст для відпочинку в {country} на сьогоднішній день')

    return result


def get_cities(llm, country):
    agent_search = get_agent(llm, [search_cities])

    messages = [SystemMessage("""
        Ти -- чат бот, який надає перелік міст для відпочинку

        ###ІНСТРУКЦІЇ###
        Отримавши назву країни надати список із 20 міст через кому де можна відпочити.

        ###ТВОЇ ІНСТРУМЕНТИ###
        * search_cities
    """)]

    return work_agent(country, messages, agent_search)


@tool
def checking_weather(cities: str, country: str) -> str:
    """
    Перевіряє погоду в цих містах та відсіює невдалі варіанти
    :param cities: Список міст, де необхідно перевірити погоду
    :param country: Країна в якій перевіряються міста
    :return: Перелік міст які можна відвідати
    """

    print('***Перевірка міст***')
    searcher = get_searcher()
    result = searcher.results(
        f'Зі списку міст {cities} залиш 10 міст де сприятлива погода для відпочинку в {country} на сьогоднішній день')

    return result

def change_system_message(text, messages):
    for message in messages:
        if isinstance(message, SystemMessage):
            message.content = text

    return messages


def filter_cities(llm, messages, country):
    agent_filter = get_agent(llm, [checking_weather])

    system_message = f"""
        Ти -- чат бот, який перевіряє стан погоди переліку міст для відпочинку визначеної країни

        ###ІНСТРУКЦІЇ###
        Отримавши перелік міст де можна відпочити перевірити стан погоди в них та надати список з десяти міст через кому де
        сприятлива погода для відпочинку.

        ###ТВОЇ ІНСТРУМЕНТИ###
        * checking_weather
    """

    messages = change_system_message(system_message, messages)

    return work_agent(country, messages, agent_filter)


@tool
def show_cities(cities: str, country: str) -> str:
    """
    Виводить кожне місто що залишилось, та причину чому його варто відвідати (коротко до двох речень)
    :param cities: Перелік міст де сприятлива погода для відпочинку
    :param country: Країна де знаходяться ці міста
    :return: Перелік міст які варто відвідати
    """

    print('***Чому варто відвідати міста***')
    searcher = get_searcher()
    result = searcher.results(
        f'Напиши коротко, до одного речення, чому ці міста {cities} в {country} варто відвідати')

    return result


def get_cities_info(llm, messages, country):
    agent_info = get_agent(llm, [show_cities])

    system_message = f"""
        Ти -- чат бот, який розповідає чому перераховані міста можна відвідати

        ###ІНСТРУКЦІЇ###
        Отримавши перелік міст де сприятлива погода, розписати коротко до одного речення
        чому ці міста можна відвідати.

        ###ТВОЇ ІНСТРУМЕНТИ###
        * show_cities
    """

    messages = change_system_message(system_message, messages)

    return work_agent(country, messages, agent_info)



def start_bot_search_cities():
    llm_search = get_llm(0.7)

    messages = []

    while True:
        country = input('Введіть країну де хочете відпочити:\n')

        if not country:
            break

        cities_messages = get_cities(llm_search, country)
        filter_messages = filter_cities(llm_search, cities_messages, country)
        messages = get_cities_info(llm_search, filter_messages, country)


start_bot_search_cities()

# інструмент -- функція
# обов'язкова документація

# def product(a: int, b: int) -> int:
#     """
#     Множить 2 цілих числа то повертає їхній добуток
#
#     :param a: перше число
#     :param b: друге число
#     :return: добуток чисел
#     """
#     print("hello from product")
#     return a * b
#
#
# def get_weather(city: str, time: str) -> str:
#     """
#     Повертає інформацію про погоду у місті в певний час доби
#
#     :param city: назва міста
#     :param time: час доби(наприклад ранок, вечір, 10:30, 4 години дня)
#     :return: інформація про погоду
#     """
#     print("hello from get_weather")
#     return f"У {city} о {time} буде сонячно"
#
#
# # інструмент для пошуку в інтернеті
# searcher = GoogleSerperAPIWrapper(serper_api_key=serper_api_key)
#
# def search(query: str) -> str:
#     """
#     Шукає інформацію в інтернеті за запитом користувача
#
#     :param query: запит користувача
#     :return: результати пошуку
#     """
#
#     results = searcher.results(query)
#     print(results)  # результати пошуку
#
#     return str(results)
#
#
# # створення агента
# agent = create_agent(
#     model=llm,   # мовна модель
#     tools=[product, get_weather, search]
# )
#
# # історія повідомлень + інструкції
#
# messages = [
#     SystemMessage(
#         """
#         Ти ввічлий чат-бот. Твоя задача давати інформативні та чіткі відповіді
#         на запити користувача.
#
#         У тебе є доступ до таких інструментів:
#         * product
#         * get_weather
#         * search -- завжди давай посилання на новини
#         """
#     )
# ]
#
# while True:
#     user_query = input("Ви: ")
#
#     if user_query == '':
#         break
#
#     # переводимо str рядок у  HumanMessage
#     human_message = HumanMessage(user_query)
#
#     # добавляємо повідослення користувача до історії
#     messages.append(human_message)
#
#     # застосування агента
#     # треба передавати словник
#     input_data = {
#         "messages": messages
#     }
#
#     response = agent.invoke(input_data)
#     # response -- словник з усією історією + відповідь моделі
#
#     # отримання всіє історії повідомлень
#     messages = response['messages']
#
#     # отримати фінальну відповідь моделі
#     answear = messages[-1]
#     print(answear.content)
#
#     # виведемння всієї історії
#     print()
#     print("Історія")
#
#     for message in messages:
#         print(repr(message))




