import streamlit as st
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

st.set_page_config(page_title="Knowledge Assistant", layout="wide")
st.title("🤖 Knowledge Assistant Chatbot")

# --- Sidebar: Upload & configuration ---
with st.sidebar:
    st.header("Settings")
    uploaded_files = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Save uploaded files to 'data' folder
if uploaded_files:
    if not os.path.exists("data"):
        os.makedirs("data")
    for file in uploaded_files:
        with open(os.path.join("data", file.name), "wb") as f:
            f.write(file.getbuffer())
    st.sidebar.success("PDFs Uploaded!")

# --- Core Functions ---
def load_docs():
    docs = []
    folder = "data"
    if os.path.exists(folder):
        for file in os.listdir(folder):
            if file.endswith(".pdf"):
                loader = PyPDFLoader(os.path.join(folder, file))
                docs.extend(loader.load())
    return docs

def split_docs(documents):
    # Guide Requirement: 500-character pieces [cite: 9]
    text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return text_splitter.split_documents(documents)

def create_vectorstore(texts):
    # Guide Requirement: Hugging Face embeddings [cite: 10]
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(texts, embeddings)
    return vectorstore

# --- Step 2: The Compliance Prompt [cite: 12] ---
# Added Few-Shot Examples as requested by the guide 
prompt_template = """
You are a specialized Knowledge Assistant. [cite: 15]
Use ONLY the provided context to answer. [cite: 16]
If the answer is not in the context, say:
'I am sorry, that information is not in my database.' [cite: 17]

Example 1:
Context: The library is open from 9 AM to 5 PM.
Question: What time does the library close?
Answer: The library closes at 5 PM.

Example 2:
Context: The library is open from 9 AM to 5 PM.
Question: Is there a cafe in the library?
Answer: I am sorry, that information is not in my database.

Context: {context}
Question: {question}
Answer:
"""

PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

# --- Knowledge Base Initialization ---
if st.sidebar.button("Load/Refresh Knowledge Base"):
    with st.spinner("Processing documents..."):
        documents = load_docs()
        if documents:
            texts = split_docs(documents)
            vectorstore = create_vectorstore(texts)

            llm = ChatGoogleGenerativeAI(
            model="gemini-3-flash-preview", 
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0
            )
            
            # Step 3: The Brain (LangChain) [cite: 19]
            qa = RetrievalQA.from_chain_type(
                llm=llm,
                retriever=vectorstore.as_retriever(),
                chain_type_kwargs={"prompt": PROMPT}
            )

            st.session_state.qa = qa
            st.sidebar.success("Knowledge Base Ready!")
        else:
            st.sidebar.error("No PDF files found in 'data' folder.")

# --- Step 4: The Interface (Streamlit) [cite: 24, 38] ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history [cite: 40]
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input [cite: 39]
if prompt := st.chat_input("Ask a question about your documents:"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if "qa" in st.session_state:
            with st.spinner("Searching..."):
                response = st.session_state.qa.run(prompt)
                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
        else:
            st.warning("Please upload PDFs and click 'Load Knowledge Base' first.")