import streamlit as st
from langchain_ollama import OllamaLLM
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from gtts import gTTS
import os
from streamlit_mic_recorder import mic_recorder
import speech_recognition as sr
import tempfile
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="AI Chatbot - Universal + PDF", layout="wide")
st.title("🤖 Smart AI Chatbot - Universal + PDF RAG + Voice")

# --- Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

# --- Sidebar: PDF Mode ---
with st.sidebar:
    st.header("📄 PDF Mode")
    uploaded_file = st.file_uploader("PDF upload karo", type="pdf")
    
    if uploaded_file:
        with st.spinner("PDF process ho raha hai..."):
            with open("temp.pdf", "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            loader = PyPDFLoader("temp.pdf")
            docs = loader.load()
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            splits = text_splitter.split_documents(docs)
            
            embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            st.session_state.vectorstore = FAISS.from_documents(splits, embeddings)
            os.remove("temp.pdf")
            st.success("PDF Ready! Ab sawal poochho")
    else:
        st.info("Universal Mode ON: Kisi bhi topic pe baat kar sakte ho")

# --- Load LLM ---
@st.cache_resource
def load_llm():
    return OllamaLLM(model="llama3.1:8b", temperature=0.3)

llm = load_llm()

# --- Chat History Dikhana ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("audio"):
            st.audio(msg["audio"])

# --- Voice + Text Input ---
st.subheader("💬 Apna sawaal likho ya bolo:")

col1, col2 = st.columns([1, 10])
with col1:
    audio = mic_recorder(start_prompt="🎤", stop_prompt="⏹️", just_once=True, key='mic')

user_query = ""

# Voice se input
if audio:
    r = sr.Recognizer()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(audio['bytes'])
        tmp_path = tmp.name
    
    with sr.AudioFile(tmp_path) as source:
        audio_data = r.record(source)
        try:
            user_query = r.recognize_google(audio_data, language='hi-IN')
            st.toast(f"Aapne bola: {user_query}")
        except:
            st.toast("Awaaz clear nahi thi")
    os.remove(tmp_path)

# Text se input
text_query = st.chat_input("Hindi/English me pucho...")
final_query = user_query if user_query else text_query

# --- RAG + LLM Logic ---
if final_query:
    st.session_state.messages.append({"role": "user", "content": final_query})
    with st.chat_message("user"):
        st.write(final_query)

    with st.chat_message("assistant"):
        with st.spinner("Soch raha hun..."):
            if st.session_state.vectorstore:  # PDF Mode
                docs = st.session_state.vectorstore.similarity_search(final_query, k=3)
                context = "\n\n".join([doc.page_content for doc in docs])
                prompt = f"Context:\n{context}\n\nQuestion: {final_query}\nAnswer in Hinglish. If not in context, use general knowledge."
            else:  # Universal Mode
                prompt = f"Answer this in Hinglish: {final_query}"
            
            answer = llm.invoke(prompt)
            st.write(answer)
            
            # Voice Output - AI bolega
            tts = gTTS(text=answer, lang='hi', slow=False)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                tts.save(tmp.name)
                audio_path = tmp.name
            
            st.audio(audio_path)
            st.session_state.messages.append({"role": "assistant", "content": answer, "audio": audio_path})