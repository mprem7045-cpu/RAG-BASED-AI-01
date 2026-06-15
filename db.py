from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

print("PDF load ho rahi hai...")
loader = PyPDFLoader("pdf_files")
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
pdf_path = os.path.join(current_dir, "pdf_files","sample-text-only-pdf-a4-sizepdf")

print("PDF load ho rahi hai...")
loader = PyPDFLoader(pdf_path)
docs = loader.load()
print("Chunks ban rahe hai...")
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)

print("Embeddings ban rahe hai... thoda time lagega")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.from_documents(chunks, embeddings)

print("DB save ho rahi hai...")
db.save_local("chroma_db")
print("Ho gaya! chroma_db folder ready hai ✅")