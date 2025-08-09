import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

# --- Step 1: Document Loading and Splitting ---
# Replace 'document.txt' with your own text file
loader = TextLoader('document.txt')
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
documents = text_splitter.split_documents(docs)

# --- Step 2: Embedding and Vector Store ---
# Initialize Mistral AI's embedding model
embeddings = MistralAIEmbeddings(api_key='NWmxHmGndL9N58DUWJBFYKRprxsXX5C3')

# Create a local vector store from the document chunks
vector = FAISS.from_documents(documents, embeddings)
retriever = vector.as_retriever()


# --- Step 3: Prompt and LLM Setup ---
# Define the prompt for the LLM
prompt = ChatPromptTemplate.from_template("""
    You are a helpful AI assistant. Use the following pieces of retrieved context to answer the question.
    If you don't know the answer, just say that you don't know, don't try to make up an answer.
    
    Context: {context}
    
    Question: {input}
""")

# Initialize the Mistral LLM
llm = ChatMistralAI(model="mistral-large-latest", api_key='NWmxHmGndL9N58DUWJBFYKRprxsXX5C3')

# --- Step 4: Create the RAG Chain ---
# Combine the documents and prompt into a single chain
document_chain = create_stuff_documents_chain(llm, prompt)

# Create the full retrieval chain
retrieval_chain = create_retrieval_chain(retriever, document_chain)

# --- Step 5: Run the Chatbot ---
user_question = "What is the main topic of the document?"
response = retrieval_chain.invoke({"input": user_question})

print(response["answer"])

# You can run a simple loop to chat with the model
while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break
    
    response = retrieval_chain.invoke({"input": user_input})
    print("Bot:", response["answer"])