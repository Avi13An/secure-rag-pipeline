import os
import warnings
from dotenv import load_dotenv 
from flask import Flask, request, jsonify, render_template

warnings.filterwarnings("ignore", category=DeprecationWarning) 

# --- ROBUST ENVIRONMENT LOADER ---
current_folder = os.path.dirname(os.path.abspath(__file__))
visible_files = os.listdir(current_folder)

if ".env" in visible_files:
    load_dotenv(os.path.join(current_folder, ".env"))
elif ".env.txt" in visible_files:
    load_dotenv(os.path.join(current_folder, ".env.txt"))

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    print("\n[CRITICAL ERROR] GROQ_API_KEY is missing!")
    exit()
# ---------------------------------

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq 
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain

# Initialize Web Server
app = Flask(__name__)
rag_chain = None

def initialize_ai():
    global rag_chain
    print("\n[SYSTEM] Booting Enterprise AI Engine...")
    loader = TextLoader("data/policy.txt")
    chunks = RecursiveCharacterTextSplitter(chunk_size=160, chunk_overlap=20).split_documents(loader.load())
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_db = Chroma.from_documents(chunks, embeddings, persist_directory="./chroma_storage")
    
    llm = ChatGroq(model_name="llama-3.1-8b-instant")
    prompt_template = ChatPromptTemplate.from_template("""
    You are a strict, secure enterprise AI assistant. 
    Answer the following question based ONLY on the provided context. 
    If the answer is not in the context, say "I do not have clearance to answer that."

    Context: {context}
    Question: {input}
    """)
    
    document_chain = create_stuff_documents_chain(llm, prompt_template)
    rag_chain = create_retrieval_chain(vector_db.as_retriever(search_kwargs={"k": 1}), document_chain)
    print("[SYSTEM] AI Engine Online and Ready.\n")

# --- WEB ROUTES ---

# 1. This serves the HTML page to the browser
@app.route('/')
def home():
    return render_template('index.html')

# 2. This is the API endpoint the JavaScript talks to
@app.route('/ask', methods=['POST'])
def ask():
    user_data = request.json
    question = user_data.get('question')
    
    if not question:
        return jsonify({"error": "No question provided"}), 400

    print(f"[NETWORK] Received query: {question}")
    
    try:
        response = rag_chain.invoke({"input": question})
        return jsonify({"answer": response['answer']})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Start the server
if __name__ == "__main__":
    initialize_ai()
    app.run(port=5000, debug=True)