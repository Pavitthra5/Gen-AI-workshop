from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from pypdf import PdfReader
from langchain_core.documents import Document



#Resume analyzer using RAG and LLM
#Retrival of document 1st step of RAG
def extract_pdf(file):
    reader = PdfReader(file)
    
    for page in reader.pages:
        text = "" #str type variable
        text += page.extract_text()
    return text

#Splitting data
def split_text(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size = 300, chunk_overlap = 50)
    return splitter.split_text(text)

#Embedding and Vector storage
def create_vector_text(text):
    chunks = split_text(text)
    docs= [Document(page_content =c) for c in chunks]
    embedding = HuggingFaceEmbeddings(model_name= "all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(docs, embedding)
    return vectorstore
