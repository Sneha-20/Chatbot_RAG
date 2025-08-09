import streamlit as st
import os

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

# --- 1. RAG Pipeline Initialization ---
# This function sets up and returns the RAG chain.
@st.cache_resource
def setup_rag_chain():
    # Document loading and splitting
    loader = TextLoader('document.txt')
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    documents = text_splitter.split_documents(docs)

    # Embedding and Vector Store
    embeddings = MistralAIEmbeddings(api_key='NWmxHmGndL9N58DUWJBFYKRprxsXX5C3')
    vector = FAISS.from_documents(documents, embeddings)
    retriever = vector.as_retriever()
    
    # Prompt and LLM Setup
    prompt = ChatPromptTemplate.from_template("""
        You are a helpful AI assistant. Use the following pieces of retrieved context to answer the question.
        If you don't know the answer, just say that you don't know, don't try to make up an answer.
        
        Context: {context}
        
        Question: {input}
    """)
    llm = ChatMistralAI(model="mistral-large-latest", api_key='NWmxHmGndL9N58DUWJBFYKRprxsXX5C3')
    
    # Create the RAG Chain
    document_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    
    return retrieval_chain

# --- 2. Streamlit UI Components ---
st.title("📄 Simple RAG Chatbot")

# Initialize the RAG chain (it will run only once due to @st.cache_resource)
retrieval_chain = setup_rag_chain()

# --- 3. Manage Chat History ---
# Initialize chat history in Streamlit's session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- 4. Handle User Input ---
# Accept user input
if prompt := st.chat_input("What is your question?"):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(prompt)

    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # Invoke the RAG chain with the user's prompt
            response = retrieval_chain.invoke({"input": prompt})
            st.markdown(response["answer"])
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response["answer"]})