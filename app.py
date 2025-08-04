import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import tempfile
import torch

# Load model once
@st.cache_resource
def load_model():
    model_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

tokenizer, model = load_model()

st.title("📄 PDF Question Answering Chatbot")
st.write("Upload a PDF once, then ask multiple questions using semantic search.")

# Session state for DB and history
if "db" not in st.session_state:
    st.session_state.db = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Upload PDF
uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

if uploaded_file and st.session_state.db is None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    # Load and split PDF
    loader = PyPDFLoader(tmp_path)
    pages = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.split_documents(pages)

    # Create embeddings and FAISS index
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = FAISS.from_documents(docs, embedding_model)
    st.session_state.db = db  # Store retriever

# Question box
if st.session_state.db:
    question = st.text_input("Ask a question from the PDF:")

    if question:
        # Retrieve top 3 relevant chunks
        retrieved_docs = st.session_state.db.similarity_search(question, k=3)
        context = "\n".join(doc.page_content for doc in retrieved_docs)

        prompt = (
            f"You are an intelligent assistant. Based on the document context, write a detailed and thoughtful answer.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n"
            f"Answer:"
        )

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=1.0,   # Add creativity
            top_p=0.9,
            do_sample=True
        )

        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
        st.session_state.chat_history.append((question, answer))

# Display chat
for q, a in st.session_state.chat_history:
    st.markdown(f"**👤You:** {q}")
    st.markdown(f"**🤖Bot:** {a}")
