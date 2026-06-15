import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma

text_folder = "speech_to_text"
db_folder = "chroma_db"

docs = []
for file in os.listdir(text_folder):
    if file.endswith(".txt"):
        with open(os.path.join(text_folder, file), "r", encoding="utf-8") as f:
            text = f.read()
            docs.append({"text": text, "source": file})

print(f"Total files loaded: {len(docs)}")

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

chunks = []
for doc in docs:
    split_texts = text_splitter.split_text(doc["text"])
    for chunk in split_texts:
        chunks.append({"content": chunk, "source": doc["source"]})

print(f"Total chunks created: {len(chunks)}")

print("Creating embeddings... ye 2-3 min lagega")
embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

texts = [chunk["content"] for chunk in chunks]
metadatas = [{"source": chunk["source"]} for chunk in chunks]

vectordb = Chroma.from_texts(texts=texts, embedding=embeddings, metadatas=metadatas, persist_directory=db_folder)
vectordb.persist()
print(f"Done! ChromaDB ban gaya '{db_folder}' folder me")