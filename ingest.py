import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from data_loader import load_all_countries   # Import from previous file

print("🚀 Starting ingestion for LingoGuide...")

# Load documents
docs = load_all_countries()
print(f"Loaded {len(docs)} country documents")

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)
chunks = text_splitter.split_documents(docs)
print(f"Created {len(chunks)} chunks")

# Use Multilingual Embeddings (Good for your multilingual goal)
embeddings = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-base",   # Excellent for multiple languages
    model_kwargs={'device': 'cpu'}
)

# Create Vector Store
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db",
    collection_name="lingoguide"
)

print("✅ Vector Database Created Successfully!")
print("LingoGuide is now ready for queries!")