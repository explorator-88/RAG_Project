import os
import json
from langchain_text_splitters import RecursiveCharacterTextSplitter   # ← Updated import
from langchain_core.documents import Document

def flatten_factbook(json_data, country_name):
    text_parts = [f"Country: {country_name}\n"]
    
    for section, content in json_data.items():
        if isinstance(content, dict):
            text_parts.append(f"\n=== {section.upper()} ===")
            for subsection, data in content.items():
                if isinstance(data, dict) and "text" in data:
                    text_parts.append(f"{subsection}: {data['text']}")
                elif isinstance(data, str):
                    text_parts.append(f"{subsection}: {data}")
    
    return "\n".join(text_parts)

def load_all_countries(data_dir="data/raw"):
    all_docs = []
    
    for filename in os.listdir(data_dir):
        if filename.endswith(".json"):
            filepath = os.path.join(data_dir, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Get country name
                country_name = "Unknown"
                if "Government" in data and "Country name" in data["Government"]:
                    country_name = data["Government"]["Country name"].get("conventional short form", {}).get("text", filename.replace(".json",""))
                
                clean_text = flatten_factbook(data, country_name)
                
                doc = Document(
                    page_content=clean_text,
                    metadata={"source": filename, "country": country_name, "type": "factbook"}
                )
                all_docs.append(doc)
                print(f"✅ Loaded: {country_name}")
                
            except Exception as e:
                print(f"❌ Error loading {filename}: {e}")
    
    return all_docs

# Test
if __name__ == "__main__":
    docs = load_all_countries()
    print(f"\nTotal documents loaded: {len(docs)}")
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = text_splitter.split_documents(docs)
    print(f"Total chunks created: {len(chunks)}")