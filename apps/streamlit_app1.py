import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
import streamlit as st

load_dotenv()
os.getenv("GROQ_API_KEY")

model = ChatGroq(
    model="llama-3.1-8b-instant"
)

st.title("Langchain-llama-3.1-8b-instant app")

template = """Question: {question}

Answer: Let's think step by step."""

prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model

question = st.chat_input("Enter your question here")

if question:
    st.write(chain.invoke({"question": question}).content)