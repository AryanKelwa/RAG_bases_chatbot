import streamlit as st
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .user-message {
        background-color: #007bff;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 15px;
        margin: 0.5rem 0;
        text-align: right;
    }
    .bot-message {
        background-color: #e9ecef;
        color: black;
        padding: 0.5rem 1rem;
        border-radius: 15px;
        margin: 0.5rem 0;
        text-align: left;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None
if 'model' not in st.session_state:
    st.session_state.model = None

@st.cache_resource
def load_documents():
    """Load and process the PDF document"""
    try:
        loader = PyPDFLoader("doc.pdf")
        pages = loader.load()
        
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        docs = splitter.split_documents(pages)
        
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore = FAISS.from_documents(docs, embeddings)
        
        return vectorstore
    except Exception as e:
        st.error(f"Error loading documents: {e}")
        return None

@st.cache_resource
def initialize_model():
    """Initialize the chat model"""
    try:
        model = init_chat_model(model="llama-3.1-8b-instant", model_provider="groq")
        return model
    except Exception as e:
        st.error(f"Error initializing model: {e}")
        return None

def chat_with_rag(query, vectorstore, model):
    """RAG chatbot function"""
    try:
        # Search for relevant documents
        relevant_docs = vectorstore.similarity_search(query, k=3)
        
        # Create context from relevant documents
        context = "\n".join([doc.page_content for doc in relevant_docs])
        
        # Create the prompt with context
        prompt = f"""Based on the following context, answer the question. If the answer cannot be found in the context, say so.

Context:
{context}

Question: {query}

Answer:"""
        
        # Get response from the model
        response = model.invoke(prompt)
        return response
    except Exception as e:
        return f"Error: {e}"

# Main app
def main():
    st.markdown('<h1 class="main-header">🤖 RAG Chatbot</h1>', unsafe_allow_html=True)
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Load documents button
        if st.button("📚 Load Documents", type="primary"):
            with st.spinner("Loading documents..."):
                st.session_state.vectorstore = load_documents()
                if st.session_state.vectorstore:
                    st.success("Documents loaded successfully!")
                else:
                    st.error("Failed to load documents")
        
        # Initialize model button
        if st.button("🚀 Initialize Model", type="primary"):
            with st.spinner("Initializing model..."):
                st.session_state.model = initialize_model()
                if st.session_state.model:
                    st.success("Model initialized successfully!")
                else:
                    st.error("Failed to initialize model")
        
        # Status indicators
        st.subheader("📊 Status")
        doc_status = "✅ Loaded" if st.session_state.vectorstore else "❌ Not Loaded"
        model_status = "✅ Ready" if st.session_state.model else "❌ Not Ready"
        
        st.write(f"Documents: {doc_status}")
        st.write(f"Model: {model_status}")
        
        # Clear chat button
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()
    
    # Main chat interface
    st.subheader("💬 Chat Interface")
    
    # Check if everything is ready
    if not st.session_state.vectorstore or not st.session_state.model:
        st.warning("⚠️ Please load documents and initialize the model first using the sidebar buttons.")
        return
    
    # Chat input
    user_input = st.chat_input("Ask a question about the document...")
    
    if user_input:
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        # Get bot response
        with st.spinner("Thinking..."):
            bot_response = chat_with_rag(
                user_input, 
                st.session_state.vectorstore, 
                st.session_state.model
            )
            st.session_state.messages.append({"role": "assistant", "content": str(bot_response)})
    
    # Display chat history
    for message in st.session_state.messages:
        if message["role"] == "user":
            st.markdown(f'<div class="user-message">{message["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="bot-message">{message["content"]}</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main() 