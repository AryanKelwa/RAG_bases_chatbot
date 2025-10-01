from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage,SystemMessage

from dotenv import load_dotenv

load_dotenv()

## document load and text splitting
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

loader = PyPDFLoader("doc.pdf")
pages = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = splitter.split_documents(pages)

# Embedding and vector store
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(docs, embeddings)

# Initialize the chat model
model = init_chat_model(model="llama-3.1-8b-instant", model_provider="groq")

# Create a simple RAG chatbot
def chat_with_rag(query):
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

# Test the chatbot
if __name__ == "__main__":
    print("RAG Chatbot initialized! Ask a question about the document.")
    print("Type 'quit' to exit.")
    
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() == 'quit':
            break
        
        try:
            response = chat_with_rag(user_input)
            print(f"\nBot: {response.content}")
        except Exception as e:
            print(f"\nError: {e}")





