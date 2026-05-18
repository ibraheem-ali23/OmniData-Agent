# 🔮 OmniData Agent: Advanced Agentic RAG System

OmniData Agent is a production-ready, hybrid **Agentic RAG (Retrieval-Augmented Generation)** system designed to seamlessly bridge the gap between structured and unstructured data. Powered by the **ReAct Framework** and **LangGraph**, it dynamically routes queries to extract insights from PDFs and Datasets (CSV/Excel) or handle general knowledge QA.

---

## Key Features & Architectural Enhancements

* 🧠 **Intelligent Query Routing:** Dynamically analyzes user intent to determine whether to fetch data from the vector store or reply directly from the LLM's internal knowledge base, optimizing latency and token usage.
* 📊 **Hybrid Data Ingestion:** Seamlessly processes **Unstructured Data** (PDF documents via semantic search) and **Structured Data** (CSV/Excel via dynamic metadata mapping and schemas).
* 🤖 **ReAct Architecture:** Implements a strict *Reasoning and Acting* loop to prevent hallucinations and provide precise, context-aware answers.
* 🎨 **Modern Midnight UI:** A sleek, fully customized Dark-Theme Streamlit interface with high-capacity configurations supporting up to **1024MB** file processing.

---

## Tech Stack

* **Core Logic:** Python 3.10+
* **Agentic Framework:** LangChain / LangGraph (ReAct Pattern)
* **LLM Provider:** Groq Cloud API (`llama-3.3-70b-versatile`)
* **Vector Database:** ChromaDB
* **Frontend:** Streamlit (Custom HTML/CSS Injection)

---

## ⚙️ Installation & Setup

1. **Clone the Repository:**
   ```bash
   git clone [https://github.com/ibraheem-ali23/OmniData-Agent.git](https://github.com/ibraheem-ali23/OmniData-Agent.git)
   cd OmniData-Agent 


2- Set Up a Virtual Environment:

Bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

3-Install Dependencies:

Bash
pip install -r requirements.txt 

4-Environment Variables:
Create a .env file in the root directory and add your Groq API Key:

Code snippet
GROQ_API_KEY=your_actual_api_key_here 


5- To start the intelligent agent, run the following command in your terminal:

Bash
streamlit run agentic_rag.py --server.maxMessageSize 1024


Verification & Evaluation Examples :
Metadata Check: 
    What are the columns and features available in the uploaded dataset? -> Extracts tabular schemas instantaneously.

Deep RAG Lookup:
    Search for a patient with cholesterol higher than 250... -> Triggers vector tools for precise lookup.
TO make a check on pdf :
    Based on the uploaded PDF, explain what is the main purpose of building an AI Agent.

General QA: مين كسب كاس العالم 2022؟ -> Routes seamlessly to baseline LLM knowledge without hitting the database.
