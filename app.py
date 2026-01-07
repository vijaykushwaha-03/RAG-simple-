
import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

# LangChain Imports
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# Load environment variables
load_dotenv()

# --- Configuration ---
st.set_page_config(page_title="RAG App (OpenRouter)", page_icon="🤖", layout="wide")

# Custom CSS for UI enhancements
st.markdown("""
    <style>
        .stChatInput {border-radius: 10px;}
        .reportview-container {background: #f0f2f6;}
        .sidebar .sidebar-content {background: #ffffff;}
    </style>
""", unsafe_allow_html=True)

# --- Functions ---

def get_llm_model(api_key, model_name="openai/gpt-5.2"):
    """Initialize the OpenRouter LLM."""
    if not api_key:
        return None
    try:
        # OpenRouter uses the OpenAI SDK but with a different base_url
        llm = ChatOpenAI(
            openai_api_key=api_key,
            openai_api_base="https://openrouter.ai/api/v1",
            model_name=model_name,
            temperature=0.3
        )
        return llm
    except Exception as e:
        st.error(f"Error initializing LLM: {e}")
        return None

def load_documents(uploaded_files):
    """
    Load documents from Streamlit uploads.
    Saves files temporarily to process them with LangChain loaders.
    """
    documents = []
    
    with tempfile.TemporaryDirectory() as temp_dir:
        for uploaded_file in uploaded_files:
            file_path = os.path.join(temp_dir, uploaded_file.name)
            
            # Write uploaded file to temp path
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Select loader based on extension
            try:
                if uploaded_file.name.endswith(".pdf"):
                    loader = PyPDFLoader(file_path)
                    documents.extend(loader.load())
                elif uploaded_file.name.endswith(".docx"):
                    loader = Docx2txtLoader(file_path)
                    documents.extend(loader.load())
                elif uploaded_file.name.endswith(".txt"):
                    loader = TextLoader(file_path)
                    documents.extend(loader.load())
                else:
                    st.warning(f"Unsupported file type: {uploaded_file.name}")
            except Exception as e:
                st.error(f"Error loading {uploaded_file.name}: {e}")
                
    return documents

def split_documents(documents):
    """Split documents into chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    return chunks

@st.cache_resource
def get_embeddings():
    """Initialize HuggingFace Embeddings (Local). Cached to avoid reloading."""
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def store_vectors(chunks, embeddings):
    """Store chunks in FAISS vector store."""
    try:
        vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)
        return vector_store
    except Exception as e:
        st.error(f"Error storing vectors: {e}")
        return None

def get_rag_chain(llm, vector_store):
    """Create the RetrievalQA chain."""
    
    # Custom Prompt Template
    template = """Use the following pieces of context to answer the question at the end. 
    If you don't know the answer, just say that the answer is not available in the provided documents, don't try to make up an answer. 
    Keep the answer concise and factual.

    Context: {context}

    Question: {question}

    Helpful Answer:"""
    
    QA_CHAIN_PROMPT = PromptTemplate.from_template(template)

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 5}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": QA_CHAIN_PROMPT}
    )
    return qa_chain

# --- Main Application Layout ---

def main():
    st.title("📄 Customizable RAG Chatbot")
    st.markdown("Powered by **OpenRouter (GPT-5.2)** and **HuggingFace Embeddings**.")

    # Sidebar for Configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # API Key Handling
        env_api_key = os.getenv("OPENROUTER_API_KEY")
        api_key = st.text_input("OpenRouter API Key", value=env_api_key if env_api_key else "", type="password")
        
        if not api_key:
            st.warning("Please enter your OpenRouter API Key.")
        
        st.divider()
        
        st.header("📂 Document Upload")
        uploaded_files = st.file_uploader(
            "Upload files (PDF, DOCX, TXT)", 
            type=["pdf", "docx", "txt"], 
            accept_multiple_files=True
        )
        
        process_button = st.button("Index Documents")
        
        if process_button and uploaded_files:
            with st.spinner("Processing documents..."):
                # 1. Load
                raw_docs = load_documents(uploaded_files)
                st.write(f"Loaded {len(raw_docs)} document pages.")
                
                # 2. Split
                chunks = split_documents(raw_docs)
                st.write(f"Split into {len(chunks)} chunks.")
                
                # 3. Embed & Store
                with st.spinner("Creating Embeddings (Local)..."):
                    embeddings = get_embeddings()
                    vector_store = store_vectors(chunks, embeddings)
                
                if vector_store:
                    st.session_state['vector_store'] = vector_store
                    st.success("Documents indexed successfully!")
                else:
                    st.error("Failed to create vector store.")
        elif process_button and not uploaded_files:
            st.warning("Please upload at least one document.")

    # Main Chat Interface
    if 'messages' not in st.session_state:
        st.session_state['messages'] = [{"role": "assistant", "content": "Hello! Upload some docs and ask me anything about them."}]

    # Display chat history
    for msg in st.session_state['messages']:
        st.chat_message(msg["role"]).write(msg["content"])

    # User Input
    if prompt := st.chat_input("Ask a question about your documents..."):
        if not api_key:
            st.error("Please provide an API Key.")
            return

        st.session_state['messages'].append({"role": "user", "content": prompt})
        st.chat_message("user").write(prompt)

        # RAG Logic
        if 'vector_store' in st.session_state:
            try:
                llm = get_llm_model(api_key)
                if llm:
                    qa_chain = get_rag_chain(llm, st.session_state['vector_store'])
                    
                    with st.spinner("Thinking..."):
                        response = qa_chain({"query": prompt})
                        result = response["result"]
                        source_docs = response["source_documents"]
                        
                        full_response = result
                        
                        # Displaying sources in an expander
                        with st.expander("View Source Documents"):
                            for i, doc in enumerate(source_docs):
                                st.markdown(f"**Source {i+1}:** {doc.metadata.get('source', 'Unknown')}")
                                st.text(doc.page_content[:200] + "...")

                        st.session_state['messages'].append({"role": "assistant", "content": full_response})
                        st.chat_message("assistant").write(full_response)
                        
            except Exception as e:
                st.error(f"An error occurred: {e}")
        else:
            st.warning("Please upload and index documents first.")
            st.session_state['messages'].append({"role": "assistant", "content": "Please upload and index documents first."})
            st.chat_message("assistant").write("Please upload and index documents first.")

if __name__ == "__main__":
    main()
