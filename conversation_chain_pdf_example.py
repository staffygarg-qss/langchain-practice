from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# --- Conversational chain imports
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory


# Load environment and API key
load_dotenv()

llm = ChatGroq(
    model="llama-3.1-8b-instant"
)

# Load PDF file
pdf_path = "data/short-story.pdf"

if not os.path.exists(pdf_path):
    print(f"Error: PDF file not found at {pdf_path}")
    exit()

print(f"Loading PDF: {pdf_path}...")
loader = PyPDFLoader(pdf_path)  # reads a PDF file and converts it into text pages.
documents = loader.load()  # list of text blocks (one per page)

print(f"Loaded {len(documents)} pages from PDF\n")

# Split documents into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=200  # Larger chunks for PDF content
)  # each chunk has ~1000 characters with 200 characters overlap
texts = splitter.split_documents(documents)

print(f"Split into {len(texts)} text chunks\n")

# Create embeddings and vectorstore
print("Creating embeddings...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)  # Convert each text chunk into a numerical representation that the model can understand

vectorstore = FAISS.from_documents(texts, embeddings)
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4}
)  # Retrieve top 4 relevant chunks

print("Vector store created!\n")

# Create conversational memory + chain
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

conversational_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,  # generates responses
    retriever=retriever,  # fetches relevant document content
    memory=memory,  # stores conversation history
)

# Interactive Q/A
print("=" * 60)
print("PDF Q&A System Ready! Ask questions about your document.")
print("Type 'quit' or 'exit' to stop.")
print("=" * 60)

while True:
    query = input("\n Your question: ").strip()

    if query.lower() in ["quit", "exit", "q"]:
        print("Goodbye!")
        break

    if not query:
        continue

    try:
        result = conversational_chain.invoke({"question": query})
        print(f"\n💡 Answer: {result['answer']}\n")
    except Exception as e:
        print(f"Error: {e}")
