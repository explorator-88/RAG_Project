from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Load Vector Store
embeddings = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-base")
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings,
    collection_name="lingoguide"
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# LLM
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0.3,
    num_ctx=8192
)

# Prompt
template = """You are LingoGuide, a helpful and accurate travel assistant.
Answer in the same language as the user's question.
Use only the provided context. Be factual and useful for travelers.

Context: {context}

Question: {question}

Answer:"""

prompt = ChatPromptTemplate.from_template(template)

# RAG Chain
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Test Function
def ask_lingoguide(question):
    print(f"🧳 Question: {question}")
    answer = chain.invoke(question)
    print(f"💡 Answer: {answer}\n")
    return answer

# Quick Test
if __name__ == "__main__":
    ask_lingoguide("Tell me about Japan for first time travelers")
    ask_lingoguide("What is the best time to visit Thailand?")
    ask_lingoguide("India ke visa requirements kya hain?")   # Test multilingual