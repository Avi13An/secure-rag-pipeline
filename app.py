import os
import warnings
from dotenv import load_dotenv 

# Hide the deprecation warnings to keep the terminal clean
warnings.filterwarnings("ignore", category=DeprecationWarning) 

# --- ROBUST ENVIRONMENT LOADER ---
# This actively hunts for your secret file, even if Windows hid the extension
current_folder = os.path.dirname(os.path.abspath(__file__))
visible_files = os.listdir(current_folder)

if ".env" in visible_files:
    load_dotenv(os.path.join(current_folder, ".env"))
elif ".env.txt" in visible_files:
    load_dotenv(os.path.join(current_folder, ".env.txt"))

# Security Check: Stop the program instantly if the key is missing
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    print("\n[CRITICAL ERROR] GROQ_API_KEY is missing!")
    print("Please ensure your .env file is saved and contains your key.")
    exit() # This safely stops the program before it crashes
# ---------------------------------

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq 
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain

def run_pipeline():
    print("\n=== SECURE RAG PIPELINE STARTING ===")
    print("--- Step 1 & 2: Loading and Slicing Document ---")
    loader = TextLoader("data/policy.txt")
    chunks = RecursiveCharacterTextSplitter(chunk_size=160, chunk_overlap=20).split_documents(loader.load())

    print("--- Step 3 & 4: Loading Embeddings and Vector DB ---")
    # Load local embedding model (no data leaves your computer yet)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    # Build local database
    vector_db = Chroma.from_documents(chunks, embeddings, persist_directory="./chroma_storage")
    
    print("\n--- Step 5: Initializing the LLM Brain ---")
    # Connect to Groq API using our securely loaded key
    llm = ChatGroq(model_name="llama-3.1-8b-instant")
    
    # Give the AI strict rules on how to answer to prevent data hallucinations
    prompt_template = ChatPromptTemplate.from_template("""
    You are a strict, secure enterprise AI assistant. 
    Answer the following question based ONLY on the provided context. 
    If the answer is not in the context, say "I do not have clearance to answer that."

    Context: {context}
    Question: {input}
    """)
    
    print("--- Step 6: Connecting Retrieval to Generation ---")
    # Build the automated data chain
    document_chain = create_stuff_documents_chain(llm, prompt_template)
    rag_chain = create_retrieval_chain(vector_db.as_retriever(search_kwargs={"k": 1}), document_chain)

    # The Test Query
    search_query = "What is the IP address of the database?"
    print(f"\nUser Question: '{search_query}'")
    
    print("--- Step 7: Generating Secure Answer ---")
    response = rag_chain.invoke({"input": search_query})
    
    print(f"\n>>> AI Final Answer:\n{response['answer']}\n")

if __name__ == "__main__":
    run_pipeline()