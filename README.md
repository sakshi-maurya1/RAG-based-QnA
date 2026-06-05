# 📄 RAG-Based Document Q&A System

A document question-answering system built using Retrieval Augmented Generation (RAG). You feed it any PDF, and it answers your questions based only on the content of that document — not from the model's general training data.

---

## 💡 What This Project Does

This system takes a PDF, breaks it into chunks, converts those chunks into vector embeddings, stores them in FAISS, and then retrieves the most relevant chunks to answer any question you ask — all powered by Google Gemini.

In one line: **Ask any question about any PDF and get accurate, document-grounded answers.**

---

## 🧠 Why I Built This

Back in 2024 I tried building a RAG pipeline for my medical chatbot project by following a tutorial — and it didn't work well. The answers were poor and irrelevant. At the time I didn't understand *why* it was failing.

After taking a proper course on Generative AI and LLMs and rebuilding everything from scratch with real understanding, I now know exactly why it failed:
- The chunk size was wrong for dense domain-specific text
- The embedding model was too general to understand medical terminology
- I didn't understand what chunk overlap actually does

This project is me rebuilding RAG properly — understanding every single step rather than copy-pasting code.

---

## 🔍 How RAG Works — Step by Step

```
1. LOAD       → Read the PDF using PyPDFLoader
2. CHUNK      → Split into smaller pieces using RecursiveCharacterTextSplitter
3. EMBED      → Convert each chunk into a vector using Google Generative AI Embeddings
4. STORE      → Save all vectors into a FAISS vector database
5. RETRIEVE   → When a question is asked, find the top-k most similar chunks
6. GENERATE   → Pass retrieved chunks as context to Gemini LLM → get grounded answer
```

The key insight: the LLM never sees the full document. It only sees the 3 most relevant chunks — this keeps it focused, fast, and accurate.

---

## 📁 Project Structure

```
rag-project/
├── rag_chain.py     # Core RAG pipeline — terminal version
├── .env             # Google API key (never pushed to GitHub)
├── .gitignore       # Ignores .env and PDF files
└── README.md
```

---

## ⚙️ Setup & Run

**1. Clone the repo**
```bash
git clone https://github.com/yourusername/rag-document-qa
cd rag-document-qa
```

**2. Install dependencies**
```bash
pip install langchain langchain-community langchain-google-genai langchain-text-splitters faiss-cpu pypdf python-dotenv
```

**3. Add your API key**

Create a `.env` file:
```
GOOGLE_API_KEY=your_google_api_key_here
```
Get your free key at: [aistudio.google.com](https://aistudio.google.com)

**4. Add your PDF**

Place any PDF in the project folder and update this line in `rag_chain.py`:
```python
loader = PyPDFLoader("your_file.pdf")
```

**5. Run it**
```bash
python rag_chain.py
```

---

## 🧪 What I Tested It On

Tested on the **"Attention Is All You Need"** research paper (the original Transformer architecture paper by Vaswani et al., 2017). Asked questions like:

- *"What is a transformer model?"*
- *"What is multi-head attention?"*
- *"What problem does the transformer architecture solve?"*

The system correctly retrieved relevant chunks from the paper and generated accurate, context-grounded answers.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.12 | Core language |
| LangChain | RAG pipeline framework |
| Google Gemini 2.5 Flash | LLM for answer generation |
| Google Generative AI Embeddings | Text to vector conversion |
| FAISS | Vector database for similarity search |
| PyPDF | PDF loading |
| Streamlit | (Planned) Web UI |

---

## 🔑 Key Things I Learned

**Chunk size matters more than you think**
For dense technical or medical text, a chunk that's too small cuts sentences mid-thought. A chunk that's too large brings in too much irrelevant context. Getting this right is a real engineering decision, not just a default setting.

**Chunk overlap prevents broken context**
Without overlap, a sentence that falls at the boundary of two chunks gets split in half — neither chunk has the complete thought. Overlap ensures boundary content appears fully in at least one chunk.

**Embeddings understand meaning, not just keywords**
If you search *"how does deep learning train itself?"* and the document says *"neural networks learn by adjusting weights"* — keyword search finds nothing. Embeddings find it because the meaning is similar even though the words are different.

**RAG is not magic — it has failure modes**
RAG fails when the embedding model doesn't understand your domain, when chunks are sized incorrectly, or when the base LLM can't interpret the retrieved context. I learned this the hard way in 2024 with my medical chatbot, which is why I eventually combined RAG with a domain fine-tuned model (MedBERT).

---

## 🚀 What I'd Add Next

- **Streamlit frontend** — drag and drop PDF upload with a proper chat UI
- **Domain-specific embedding model** — for better retrieval on technical or medical documents
- **Swap vector stores** — test ChromaDB and Pinecone vs FAISS
- **Fine-tuned LLM backend** — plug in a domain-specific model instead of general Gemini
- **Multi-document support** — load and query across multiple PDFs at once
