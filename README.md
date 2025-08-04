# PDF-QA-ChatBot
# 📄 PDF Question Answering Chatbot 🤖

This is a Streamlit-based chatbot that allows you to upload a PDF and ask questions about it. The bot uses semantic search (FAISS + HuggingFace Embeddings) and a language model (FLAN-T5) to generate intelligent and creative answers.

---

## 🚀 Features

- Upload any PDF document
- Asks natural language questions from the PDF
- Uses semantic similarity search with FAISS
- Generates creative answers using FLAN-T5 (via HuggingFace Transformers)
- Keeps chat history during session

---

## 📦 Requirements

Install dependencies from `requirements.txt`:

```bash
pip install -r requirement.txt
```

🧠 How it Works
PDF is split into chunks
Embeddings are generated using all-MiniLM-L6-v2
Chunks are stored in FAISS for fast retrieval
Top-k relevant chunks are retrieved for each question
A detailed answer is generated using google/flan-t5-base model

```bash
streamlit run app.py
```
The app will open in your browser
Upload your PDF
Ask your question in the input box

📫 Contact
Developed by 
## Kamla Safdar
