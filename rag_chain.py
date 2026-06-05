from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

# STEP 1 - Load
print("Loading document...")
loader = PyPDFLoader("sample1.pdf")
documents = loader.load()
print(f"Loaded {len(documents)} pages")

# STEP 2 - Chunk
print("Chunking...")
splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
chunks = splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks")

# STEP 3 & 4 - Embed and Store
print("Creating embeddings and storing in FAISS...")
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vectorstore = FAISS.from_documents(chunks, embeddings)
print("Vector store ready!")

# STEP 5 & 6 - Retrieve and Generate
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant. 
Answer the question using ONLY the context provided below.
If the answer is not in the context, say 'I don't know based on this document.'

Context: {context}"""),
    ("human", "{question}")
])

def ask(question: str):
    chunks_found = vectorstore.similarity_search(question, k=3)
    context = "\n\n".join([chunk.page_content for chunk in chunks_found])
    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})
    print(f"\nQuestion: {question}")
    print(f"\nAnswer: {response.content}")
    print(f"\nUsed {len(chunks_found)} chunks as context")

ask("What is a transformer model?")
ask("What is multi head attention?")