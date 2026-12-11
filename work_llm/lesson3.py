import os
import dotenv

from typing import List, Dict
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser


# створити llm
def get_llm_model(temp: float | int) -> ChatGoogleGenerativeAI:
    dotenv.load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")

    return ChatGoogleGenerativeAI(
        model='gemini-3.5-flash-lite',
        api_key=api_key,
        temperature=temp
    )


# ====================================================================================================== #
# Завдання 1
# Напишіть модель для рекомендації книг з двох ланцюгів:
#  Перший ланцюг отримує назву книги та визначає її жанр
#  Другий отримує назву книги, жанр та повертає список
# схожих книг(того ж самого жанру та іншого)


def get_parser_book():
    class ParserBook(BaseModel):
        book_name: str = Field(description='Назва введеної книги')
        genre: str = Field(description='Жанр книги, не більше 3 слів')

    return PydanticOutputParser(pydantic_object=ParserBook)


def get_book_data(llm, book_name):
    parser_book= get_parser_book()
    instructions = parser_book.get_format_instructions()

    prompt = PromptTemplate.from_template("""
        Ти -- світовий бібліотекар та знаєш про всі книги світу
        ЗАВДАННЯ: визначити жанр книги
        
        ###ІНСТРУКЦІЇ###
        Відповідь має бути не більше трьох слів
        
        ###ФОРМАТ ВІДПОВІДІ###
        {format_response}
        
        ###ВХІДНІ ДАНІ###
        Назва книги: {book_name}        
    """,
    partial_variables={"format_response": instructions}
    )

    chain = prompt | llm | parser_book

    response = chain.invoke({
        "book_name": book_name,
    })

    return response


def get_parser_books():
    class ParserBooks(BaseModel):
        books: List[str] = Field(description='Список книг необхідного жанру')

    return PydanticOutputParser(pydantic_object=ParserBooks)


def get_books(llm, book_data):
    parser_books = get_parser_books()
    instructions = parser_books.get_format_instructions()

    prompt = PromptTemplate.from_template("""
        Ти -- світовий бібліотекар та знаєш про всі книги світу
        ЗАВДАННЯ: надати список схожих книг за жанром
        
        ###ІНСТРУКЦІЇ###
        Кількість рекомендованих книг не більше 20.
        Не включай у список введену книгу
        
        ###ФОРМАТ ВІДПОВІДІ###
        {format_response}
        
        ###ВХІДНІ ДАНІ###
        Назва книги: {book_name}, жанр книги: {genre}
    """,
    partial_variables={"format_response": instructions}
    )

    chain = prompt | llm | parser_books
    data_request = book_data.model_dump()
    response = chain.invoke(data_request)

    return response.books


def start_books_model(book_name):
    llm_model = get_llm_model(0.7)
    book_data = get_book_data(llm_model, book_name)
    books = get_books(llm_model, book_data)

    print(f'Book: {book_data.book_name}\n'
          f'Genre: {book_data.genre}\n'
          f'Books: \n{books}')


# start_books_model(
#     'Хіба ревуть воли як ясла повні'
# )


# ====================================================================================================== #
# Завдання 2
# Напишіть модель для генерації листа:
#  Перший ланцюг отримує короткий опис листа та
# генерує основний зміст
#  Другий ланцюг отримує основний зміст та стиль
# листа(формальний, неформальний, тощо) та генерує лист

def get_parser_main():
    class ParserMainLetter(BaseModel):
        main_letter: str = Field(description='Основний зміст листа')

    return PydanticOutputParser(pydantic_object=ParserMainLetter)


def get_main_letter(llm, letter_description):
    parser_main_letter = get_parser_main()
    instructions = parser_main_letter.get_format_instructions()

    prompt = PromptTemplate.from_template("""
        Ти -- професійний редактор листів
        ЗАВДАННЯ: за отриманим описом згенерувати основний зміст листа

        ###ІНСТРУКЦІЇ###
        Відповідь має бути не більше пʼяти речень

        ###ФОРМАТ ВІДПОВІДІ###
        {format_response}

        ###ВХІДНІ ДАНІ###
        Опис листа: {letter_description}        
    """,
    partial_variables={"format_response": instructions}
    )

    chain = prompt | llm | parser_main_letter

    response = chain.invoke({
        "letter_description": letter_description,
    })

    return response.main_letter


def get_parser_letter():
    class ParserLetter(BaseModel):
        letter: str = Field(description='Лист відповідно до обраного стилю')

    return PydanticOutputParser(pydantic_object=ParserLetter)


def get_letter(llm, data_letter):
    parser_letter = get_parser_letter()
    instructions = parser_letter.get_format_instructions()

    prompt = PromptTemplate.from_template("""
        Ти -- професійний редактор листів
        ЗАВДАННЯ: за отриманим основним змістом та стилем листа згенерувати листа

        ###ІНСТРУКЦІЇ###
        Відповідь має бути не більше десяти речень

        ###ФОРМАТ ВІДПОВІДІ###
        {format_response}

        ###ВХІДНІ ДАНІ###
        Основний зміст листа: {main_letter}, стиль листа: {letter_style}
    """,
    partial_variables={"format_response": instructions}
    )

    chain = prompt | llm | parser_letter
    response = chain.invoke(data_letter)

    return response.letter


def start_letter_model(letter_description, letter_style):
    llm_model = get_llm_model(0.7)
    main_letter = get_main_letter(llm_model, letter_description)

    data_letter = {
        'main_letter': main_letter,
        'letter_style': letter_style,
    }

    letter = get_letter(llm_model, data_letter)

    print(f'Основний зміст листа: {main_letter}\n'
          f'ЛИСТ: \n{letter}')


# start_letter_model(
#     'Лист про купівлю магазину памперсів',
#     'формальний'
# )


# ====================================================================================================== #
# Завдання 3
# Напишіть модель для генерації резюме:
#  Перший ланцюг отримує опис вакансії та повертає
# основні навички, які необхідні
#  Другий ланцюг отримує основні навички та опис
# кандидата і генерує резюме

def get_skills_parser(llm):
    class ParserSkills(BaseModel):
        skills: List[str] = Field(description='Список необхідних навичок для вакансії')

    return PydanticOutputParser(pydantic_object=ParserSkills)

def extract_skills(llm, job_description):
    parser_skills = get_skills_parser(llm)
    instructions = parser_skills.get_format_instructions()

    prompt = PromptTemplate.from_template("""
        Ти - професійний редактор резюме
        ЗАВДАННЯ: за отриманим описом вакансії надати список необхідних основних навичок

        ###ІНСТРУКЦІЇ###
        Кількість основних навичок має бути не більше пʼяти.
        Навички обираються тільки ті без яких виконання завдань за вакансією не можливе

        ###ФОРМАТ ВІДПОВІДІ###
        {format_response}

        ###ВХІДНІ ДАНІ###
        Опис вакансії: {job_description}
        
    """, partial_variables={"format_response": instructions})

    chain = prompt | llm | parser_skills

    response = chain.invoke({
        'job_description': job_description
    })

    return response.skills


def get_resume_parser():
    class ParserResume(BaseModel):
        full_name: str = Field(description='Прізвище та імʼя кандидата')
        salary: str = Field(description='Очікувана зарплатня')
        skills: List[str] = Field(description='Навички, якими володіє кандидат')
        experience: List[str] = Field(description='Перелік посад, яких працював кандидат')
        education: List[str] = Field(description='Перелік навчальних закладів та курсів, які проходив кандидат')

    return PydanticOutputParser(pydantic_object=ParserResume)


def get_resume(llm, data_resume):
    resume_parser = get_resume_parser()
    instructions = resume_parser.get_format_instructions()

    prompt = PromptTemplate.from_template("""
        Ти - професійний редактор резюме
        ЗАВДАННЯ: за отриманим переліком навичок для вакансій та описом кандидата зроби ідеальне резюме для кандидата

        ###ІНСТРУКЦІЇ###
        Структура резюме має відповідати формату відповіді

        ###ФОРМАТ ВІДПОВІДІ###
        {format_response}

        ###ВХІДНІ ДАНІ###
        Перелік навичок для вакансії: {skills}, Опис кандидата: {candidate_description}
    """, partial_variables={'format_response': instructions})

    chain = prompt | llm | resume_parser

    response = chain.invoke(data_resume)

    return response.model_dump()


def start_model_resume(job_description, candidate_description):
    llm_resume = get_llm_model(0.7)
    skills = extract_skills(llm_resume, job_description)

    data_resume = {
        'skills': skills,
        'candidate_description': candidate_description
    }

    resume = get_resume(llm_resume, data_resume)

    for key, value in resume.items():
        print(f'{key}: \n {value}')



job_descr = """
Вакансія: Python-розробник (Junior/Middle)

Про компанію:
Ми продуктова IT-компанія, що створює вебсервіси для автоматизації бізнесу.

Обов'язки:
- розробляти та підтримувати серверну частину вебзастосунків на Python;
- створювати REST API та інтегрувати сторонні сервіси;
- проєктувати бази даних та оптимізувати запити;
- писати тести та брати участь у code review.

Вимоги:
- від 1 року комерційного досвіду з Python;
- знання ООП та основних структур даних;
- досвід роботи з FastAPI або Django;
- впевнене знання SQL (PostgreSQL);
- досвід роботи з Git;
- англійська на рівні читання технічної документації.

Буде перевагою:
- Docker, CI/CD;
- досвід роботи з LLM та LangChain.

Ми пропонуємо:
- віддалений або гібридний формат;
- гнучкий графік;
- оплачувану відпустку та лікарняні;
- менторство і можливості для професійного росту.
"""

candidate_descr = """
Іван Петренко. 1,5 року розробляю на Python. Працював з FastAPI, PostgreSQL та Git,
створював REST API для інтернет-магазину. Трохи знайомий з Docker та LangChain.
Освіта: бакалавр комп'ютерних наук. Англійська: B1.
"""

start_model_resume(job_descr, candidate_descr)

# Користувач задає питання.
# Потрібно дати відповіть та запропопонувати цікаві факти по тій
# же темі що і питання

# # варіант 1 -- все в один промпт
# prompt = PromptTemplate.from_template(
#     """
#     Ти -- чатбот для навчання. Твоя задача давати відповідь на питання.
#     Також потрібно запропонувати декілька цікавих фактів по тій же темі
#     що і питання
#
#     ### Питання
#     {question}
#     """
# )
#
# chain1 = prompt | llm
#
# response = chain1.invoke({
#     "question": "Коли була висадка на місяць"
# })
#
# print(response)


# варіант 2 -- розьити на 2 кроки
# дати відповідь та визначити тему питання
# згенерувати цікаві факти по темі

# пишемо парсер

# структура відповіді
# class ParserResult(BaseModel):
#     question_answer: str = Field(description="Answer to user question")
#     topics: List[str] = Field(description="список пов'язаних тем до питання")


# створення парсера
# parser = PydanticOutputParser(pydantic_object=ParserResult)

# інструкція для llm як має виглядати відповідь
# instructions = parser.get_format_instructions()


# prompt = PromptTemplate.from_template(
#     """
#     Ти -- чатбот для навчання. Твоя задача давати відповідь на питання.
#     Також потрібно визначити теми які відносяться до цього питання
#
#     ### Питання
#     {question}
#
#     ### ФОРМАТ ВІДПОВІДІ
#     {instructions}
#     """,
#     partial_variables={"instructions": instructions}  # одразу передаємо інструкції
# )
#
# llm = llm.with_structured_output(ParserResult)
# chain = prompt | llm
#
# question = input("Введіть питання: ")
#
# response = chain.invoke({
#     "question": question,
# })
#
# print(f"Відповідь: {response.question_answer}")

# # print(response)
# # print(type(response))
# #
# # print(response.question_answer)
# # print(response.topics)
#
# # генерація цікавих фактів на основі тем
# class FactResponse(BaseModel):
#     facts: List[str] = Field(description="список цікавих фактів розом з їхнім описом")
#
#
# # створення парсера
# parser = PydanticOutputParser(pydantic_object=FactResponse)
#
# # інструкція для llm як має виглядати відповідь
# instructions = parser.get_format_instructions()
#
# prompt = PromptTemplate.from_template(
#     """
#     Ти -- генератор цікавих фактів. Твоя задача навести 5 цікавих фактів
#     на задані теми
#
#     ### ТЕМИ
#     {topics}
#
#     ### ФОРМАТ ВІДПОВІДІ
#     {instructions}
#     """,
#     partial_variables={"instructions": instructions}  # одразу передаємо інструкції
# )
#
# chain2 = prompt | llm | parser
#
# response = chain2.invoke(
#     {
#         "topics": response.topics
#     }
# )
#
# facts = response.facts
#
# print("Цікаві факти")
# for fact in facts:
#     print(fact)
#
# whole_chain = chain | chain2