import os
import glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

current_dir = os.path.dirname(os.path.abspath(__file__))
pdf_folder = os.path.join(current_dir, "pdf_files")

print("Saari PDF load ho rahi hai...")
all_docs = []

# pdf_files folder ki saari .pdf file dhoond lo
for pdf_file in glob.glob(os.path.join(pdf_folder, "*.pdf")):
    print(f"Padh raha hu: {os.path.basename(pdf_file)}")
    loader = PyPDFLoader(pdf_file)
    docs = loader.load()
    
    # Har page ke saath file ka naam chipka do
    for doc in docs:
        doc.metadata["source"] = os.path.basename(pdf_file)
    
    all_docs.extend(docs)

print(f"Total {len(all_docs)} pages mil gaye")
print("Chunks ban rahe hai...")
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(all_docs)

print("Embedding bana rahe hai...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

print("DB save ho raha hai...")
vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local("chroma_db")

print("Ho gaya! Saari PDF merge ho gayi chroma_db me")