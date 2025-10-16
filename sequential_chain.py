from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment and API key
load_dotenv()

# Initialize Gemini model
model = ChatGroq(
    model="llama-3.1-8b-instant"
)

# Create prompts
prompt1 = PromptTemplate(
    template="Generate a detailed report on {topic}", input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="Generate a 5 pointer summary from the following text:\n{text}",
    input_variables=["text"],
)

# Initialize output parser
parser = StrOutputParser()

# Chain prompts and model
chain = prompt1 | model | parser | prompt2 | model | parser

# Invoke chain
result = chain.invoke({"topic": "Artificial Intelligence"})
print(result)
