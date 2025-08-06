import os

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TextSplitter, RecursiveCharacterTextSplitter
from openai import embeddings
from regex import search

load_dotenv()

PERSIST_PATH = "faiss_index"

# Activating the PDF path
def get_path(pdf_path):
    loader = PyPDFLoader(file_path= pdf_path)
    pages = loader.load()
    all_texts = "\n".join(page.page_content for page in pages)
    return all_texts

# Split text into smaller chunks
def split_text_to_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        length_function=len
    )
    return splitter.split_text(text)

# Store chunks in a vector base
def vectore_base(chunks):
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=os.environ.get("OPENAI_API_KEY")
    )

    if os.path.exists(PERSIST_PATH):
        print("Loading existing FAISS vector store....")
        vectorstore = FAISS.from_texts(chunks, embedding=embeddings)
        vectorstore.save_local(PERSIST_PATH)
        return vectorstore

    else:
        print("Creating new FAISS vector store....")
        vectorstore = FAISS.from_texts(chunks, embedding=embeddings)
        vectorstore.save_local(PERSIST_PATH)
        return vectorstore

#Processing the knowledge
def process_knowledge(pdf_path):
    texts = get_path(pdf_path)
    chunks = split_text_to_chunks(texts)
    vectorestore = vectore_base(chunks)
    return vectorestore

# Retrieval system
def get_retriever(vectorestore, k=3):
    return vectorestore.as_retriever(search_kwargs={"k": k})

pdf_path = "kb/Selcom_Pesa_Knowledge_Base.pdf"
vectorestore = process_knowledge(pdf_path)

#result = vectorestore.similarity.search("What is the document about?")