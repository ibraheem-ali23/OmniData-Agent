import streamlit as st
import os
import pandas as pd
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, CSVLoader
from langchain_core.documents import Document
from langchain.tools import tool
from langgraph.prebuilt import create_react_agent

load_dotenv()


st.set_page_config(page_title="OmniData Agent", page_icon="🔮", layout="centered")

st.markdown('<p style="font-size: 44px; font-weight: 800; color: #4ECDC4;">🔮 OmniData Agent</p>', unsafe_allow_html=True)
st.markdown('<p style="font-size: 18px; color: #aaa;">Advanced AI Agent for File Insights & Smart Reasoning</p>', unsafe_allow_html=True)

if not os.getenv("GROQ_API_KEY"):
    st.error("⚠️ Please add your GROQ_API_KEY to the .env file first!")
    st.stop()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2", 
    model_kwargs={'local_files_only': True}
)

DB_DIR = "chroma_db"
DOCS_DIR = "documents"
os.makedirs(DOCS_DIR, exist_ok=True)


def get_vectorstore():
    all_files = [f for f in os.listdir(DOCS_DIR) if f.endswith('.pdf') or f.endswith('.csv') or f.endswith('.xlsx') or f.endswith('.xls')]
    if not all_files:
        return None
        
    if os.path.exists(DB_DIR) and len(os.listdir(DB_DIR)) > 0:
        return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
        
    all_docs = []
    for file in all_files:
        file_path = os.path.join(DOCS_DIR, file)
        
        if file.endswith('.pdf'):
            loader = PyPDFLoader(file_path)
            all_docs.extend(loader.load())
            
        elif file.endswith('.csv'):
            loader = CSVLoader(file_path=file_path)
            all_docs.extend(loader.load())
            
        elif file.endswith('.xlsx') or file.endswith('.xls'):
            df = pd.read_excel(file_path)
            for index, row in df.iterrows():
                row_text = ", ".join([f"{col}: {val}" for col, val in row.items()])
                doc = Document(page_content=row_text, metadata={"source": file, "row": index})
                all_docs.extend([doc])
        
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=60)
    chunks = text_splitter.split_documents(all_docs)
    
    vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)
    return vectorstore

vectorstore = get_vectorstore()

def get_datasets_schema_info():
    schema_info = ""
    if not os.path.exists(DOCS_DIR):
        return schema_info
        
    for file in os.listdir(DOCS_DIR):
        file_path = os.path.join(DOCS_DIR, file)
        if file.endswith('.csv'):
            try:
                df = pd.read_csv(file_path, nrows=0) # بنقرا الهيدر بس في ثانية بدون تحميل داتا
                schema_info += f"- Dataset File '{file}' columns/features: {', '.join(df.columns)}\n"
            except Exception:
                pass
        elif file.endswith('.xlsx') or file.endswith('.xls'):
            try:
                df = pd.read_excel(file_path, nrows=0)
                schema_info += f"- Dataset File '{file}' columns/features: {', '.join(df.columns)}\n"
            except Exception:
                pass
    return schema_info


@tool
def search_knowledge_base(query: str) -> str:
    """Use this tool ONLY to search the database/dataset for specific rows, patient records, textual info, or deep facts inside uploaded files."""
    if not vectorstore:
        return "No database available."
    docs = vectorstore.similarity_search(query, k=2)
    return "\n\n".join([f"[Data Found]: {doc.page_content}" for doc in docs])

tools = [search_knowledge_base]


agent_executor = create_react_agent(llm, tools)


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if user_query := st.chat_input("Ask a question about your data, or start a general conversation..."):
    st.chat_message("user").write(user_query)
    st.session_state.chat_history.append({"role": "user", "content": user_query})
    
    with st.chat_message("assistant"):
        with st.spinner("الـ Agent يفكر ويتخذ القرار..."):
            
            
            dynamic_schemas = get_datasets_schema_info()
            
            
            system_prompt = f"""You are a highly intelligent AI Data Assistant operating under the ReAct framework (Reasoning and Acting).
            
            GLOBAL METADATA (Dynamically extracted dataset structures):
            {dynamic_schemas}
            
            CRITICAL RULES FOR TOOL USAGE:
            1. You have ONE tool: 'search_knowledge_base'.
            2. If the user asks general questions about the dataset schema, columns, or available features (e.g., 'ايه هي الاعمدة', 'what columns do you have'), DO NOT CALL ANY TOOL. Use the GLOBAL METADATA provided above to answer the user directly and list the exact column names.
            3. If the user query is a casual greeting or chat (e.g., 'hello', 'hi', 'اسمي ابراهيم', 'كيف حالك'), DO NOT CALL ANY TOOL. Just respond politely.
            4. ONLY call the 'search_knowledge_base' tool if the user is asking for specific row lookups, detailed text contents, statistics, or patient facts that require searching the chunks.
            5. Always reply to the user in the exact same language they used."""
            
            messages = [
                ("system", system_prompt),
                ("human", user_query)
            ]
            
            try:
                response = agent_executor.invoke({"messages": messages})
                output_text = response["messages"][-1].content
                st.write(output_text)
                st.session_state.chat_history.append({"role": "assistant", "content": output_text})
            except Exception as e:
                st.error(f"حصل مشكلة: {str(e)}")

