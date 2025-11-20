"""Agent configuration for CrewAI agents"""
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL", "gpt-4"),
    temperature=0.7,
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

