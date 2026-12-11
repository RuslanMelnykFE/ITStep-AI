import os
import dotenv

from typing import List, Dict
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser


# створити llm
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
# Напишіть модель для генерації персонального плану
# тренувань з двох ланцюгів:
#  Перший ланцюг отримує мету тренування(схуднення,
# набір м’язів, тощо) та повертає список вправ
#  Другий ланцюг отримує список вправ, рівень
# підготовки користувача(низький, середній,
# професіонал) та кількість часу на тиждень(в годинах)
# і повертає план тренувань


def get_parser_exercises():
    class ParserExercise(BaseModel):
        exercises: List[str] = Field(description='Список вправ для тренування')

    return PydanticOutputParser(pydantic_object=ParserExercise)


def get_parser_plan():
    class TrainingDay(BaseModel):
        day: str = Field(description='День тижня для тренування')
        duration_minutes: int = Field(description='Час тренування в хвилинах')
        exercises: List[str] = Field(description='Перелік вправ з кількістю повторень та навантажень')

    class ParserPlane(BaseModel):
        plane_name: str = Field(description='Назва плану тренування')
        days: List[TrainingDay] = Field(description='Дні тренування з вправами тренування')

    return PydanticOutputParser(pydantic_object=ParserPlane)


def get_exercises(llm, training_goal):
    parser_exercises = get_parser_exercises()
    instructions = parser_exercises.get_format_instructions()

    prompt = PromptTemplate.from_template("""
        Ти -- професійний персональний фітнес тренер
        
        ЗАВДАННЯ: Відповідно до отриманої мети тренування надати список вправ
        
        ###ІНСТРУКЦІЇ###
        Максимальна кількість вправ на день - сім, та не повинна враховувати розминку та заминку.
        Тренування проводити три рази в тиждень
        
        ###ФОРМАТ ВІДПОВІДІ###
        {format_response}
        
        ###ВХІДНІ ДАНІ###
        Мета тренування: {training_goal}
    """, partial_variables={'format_response': instructions})

    chain = prompt | llm | parser_exercises
    response = chain.invoke({'training_goal': training_goal})

    return response.exercises


def get_plan(llm, data_plane):
    parser_plan = get_parser_plan()
    instructions = parser_plan.get_format_instructions()

    prompt = PromptTemplate.from_template("""
        Ти -- професійний персональний фітнес тренер
        
        ЗАВДАННЯ: Відповідно до вхідних даних надати план тренування на тиждень
        
        ###ІНСТРУКЦІЇ###
        Максимальна кількість вправ на день - сім,  без враховування розминку та заминку.
        Тренування проводити три рази в тиждень
        
        ###ФОРМАТ ВІДПОВІДІ###
        {format_response}
        
        ###ВХІДНІ ДАНІ###
        Список вправ: {exercises}
        Рівень підготовки користувача: {fitness_level}
        Тривалість тренування на тиждень в годинах: {hours_per_week}
    """, partial_variables={'format_response': instructions})

    chain = prompt | llm | parser_plan
    response = chain.invoke(data_plane)

    return response.model_dump()

def start_model_plan(training_goal, fitness_level, hours_per_week):
    llm_plan = get_llm(0.7)
    exercises = get_exercises(llm_plan, training_goal)

    data_plan = {
        'exercises': exercises,
        'fitness_level': fitness_level,
        'hours_per_week': hours_per_week
    }

    plane = get_plan(llm_plan, data_plan)

    for key, values in plane.items():
        print(f'{key}: \n {values}')


start_model_plan(
    'похудіння',
    'середній',
    8
)

