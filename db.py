from langchain.schema import BaseChatMessageHistory
from langchain.schema.messages import messages_from_dict, messages_to_dict
from langchain.chains import ConversationalRetrievalChain
from langchain_groq import ChatGroq
from pymongo import MongoClient
from chatbot import vectorstore


class MongoDBChatMessageHistory(BaseChatMessageHistory):
    def __init__(self, connection_string: str, db_name: str, collection_name: str, session_id: str):
        self.client = MongoClient(connection_string)
        self.collection = self.client[db_name][collection_name]
        self.session_id = session_id

    @property
    def messages(self):
        """Fetch messages for this session_id"""
        docs = list(self.collection.find({"session_id": self.session_id}).sort("timestamp", 1))
        return messages_from_dict([doc["message"] for doc in docs])

    def add_message(self, message):
        """Add new message"""
        self.collection.insert_one({
            "session_id": self.session_id,
            "message": messages_to_dict([message])[0],
            "timestamp": message.additional_kwargs.get("timestamp") or None
        })

    def clear(self):
        """Clear all messages for this session"""
        self.collection.delete_many({"session_id": self.session_id})



from langchain.memory import ConversationBufferMemory

def get_memory_for_user(user_id):
    chat_history = MongoDBChatMessageHistory(
        connection_string="mongodb+srv://aryanxalt:Xalt321@cluster0.yry0vuh.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0",
        db_name="chatbot_db",
        collection_name="chat_histories",
        session_id=f"user:{user_id}"
    )
    return ConversationBufferMemory(
        memory_key="chat_history",
        chat_memory=chat_history,
        return_messages=True
    )




llm = ChatGroq(
    groq_api_key="your_groq_api_key",
    model="mixtral-8x7b-32768"
)
retriever = vectorstore.as_retriever()

def get_user_chain(user_id):
    memory = get_memory_for_user(user_id)
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory
    )

# Usage
chain = get_user_chain(user_id="aryan123")
response = chain({"question": "What did we talk about last time?"})
print(response["answer"])