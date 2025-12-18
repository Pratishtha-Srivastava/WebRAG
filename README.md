# DocuRAG – Web-based Retrieval Augmented Generation Application

DocuRAG is an interactive web-based Retrieval-Augmented Generation (RAG) application that allows users to scrape website content and ask natural language questions based on the extracted information. The system retrieves relevant website content using semantic search and generates accurate answers using Large Language Models.

This project is implemented for learning and demonstration purposes and does not copy or reproduce proprietary systems.

## Features
- Website content scraping using HTTP requests
- HTML parsing and document loading
- Text chunking for efficient retrieval
- Semantic embeddings using OpenAI
- Vector similarity search with FAISS
- Retrieval-Augmented Generation (RAG) pipeline
- Context-aware question answering
- Interactive Streamlit-based user interface

## Tech Stack
- Python
- Streamlit
- LangChain
- OpenAI (LLMs and Embeddings)
- FAISS
- BeautifulSoup
- Requests
- NumPy


## Setup Instructions
1. Clone the repository
2. (Optional) Create and activate a virtual environment
3. Install dependencies using:
pip install -r requirements.txt
4. Set your OpenAI API key:
- Create a `.env` file or
- Enter the API key via the Streamlit sidebar at runtime
5. Run the application:
streamlit run app.py
