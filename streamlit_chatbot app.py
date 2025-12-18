"""
DocuRAG – Web-based Retrieval Augmented Generation (RAG) Application

This Streamlit application scrapes website content, processes it into text chunks,
generates embeddings using OpenAI, stores them in FAISS, and allows users to ask
questions based on the scraped content using an LLM-powered RAG pipeline.

This is a practice implementation for educational purposes. I do not intend to copy
or infringe upon any proprietary code or intellectual property.
"""

import os
import requests
import tempfile
import numpy as np
import streamlit as st
from bs4 import BeautifulSoup

from langchain.text_splitter import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.document_loaders import BSHTMLLoader


# =========================
# Configuration
# =========================

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
MAX_TOKENS = 8192
MODEL_NAME = "gpt-4o-mini"
TEMPERATURE = 0.4

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")


# =========================
# Utility Functions
# =========================

def get_api_key():
    """Fetch OpenAI API key from environment or user input."""
    if OPENAI_API_KEY:
        return OPENAI_API_KEY
    return st.sidebar.text_input("Enter your OpenAI API key:", type="password")


def fetch_html(url):
    """Fetch raw HTML from a website."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/91.0.4472.124 Safari/537.36"
        )
    }
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        return response.text
    except requests.RequestException as e:
        st.error(f"Error fetching the website: {e}")
        return None


def process_website(url):
    """Load, clean, and split website content into chunks."""
    html_content = fetch_html(url)
    if not html_content:
        return []

    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".html") as temp_file:
        temp_file.write(html_content)
        temp_path = temp_file.name

    try:
        loader = BSHTMLLoader(temp_path)
        documents = loader.load()
    except ImportError:
        loader = BSHTMLLoader(temp_path, bs_kwargs={"features": "html.parser"})
        documents = loader.load()
    finally:
        os.unlink(temp_path)

    st.write(f"**Documents loaded:** {len(documents)}")

    splitter = CharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    texts = splitter.split_documents(documents)

    st.write(f"**Text chunks created:** {len(texts)}")
    return texts


def rag_pipeline(query, qa_chain, vectorstore):
    """Run similarity search and generate an answer."""
    relevant_docs = vectorstore.similarity_search_with_score(query, k=5)

    st.write("**Top relevant chunks:**")
    for i, (doc, score) in enumerate(relevant_docs, 1):
        st.write(f"{i}. Score: {score:.4f}")
        st.text(doc.page_content[:200] + "...")

    response = qa_chain.invoke({"query": query})
    return response["result"]


# =========================
# Main Application
# =========================

def main():
    st.set_page_config(page_title="Web Scraping RAG Pipeline", layout="wide")
    st.title("📄 Enhanced Web Scraping RAG Pipeline")
    st.write("Scrape any website and ask questions using a RAG-based LLM system.")

    # Sidebar configuration
    st.sidebar.header("Configuration")
    api_key = get_api_key()
    if not api_key:
        st.sidebar.warning("Please enter your OpenAI API key.")
        st.stop()
    os.environ["OPENAI_API_KEY"] = api_key

    # Session state initialization
    if "embeddings" not in st.session_state:
        st.session_state.embeddings = OpenAIEmbeddings()

    if "llm" not in st.session_state:
        st.session_state.llm = ChatOpenAI(
            model_name=MODEL_NAME,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS
        )

    if "PROMPT" not in st.session_state:
        template = """Context: {context}

Question: {question}

Answer concisely using only the provided context.
If insufficient information exists, say so.
If the question is generic, answer it normally.
"""
        st.session_state.PROMPT = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )

    url = st.text_input("Enter website URL")

    if st.button("Process Website"):
        with st.spinner("Processing website..."):
            texts = process_website(url)
            if texts:
                st.session_state.vectorstore = FAISS.from_documents(
                    texts, st.session_state.embeddings
                )
                st.session_state.qa_chain = RetrievalQA.from_chain_type(
                    llm=st.session_state.llm,
                    chain_type="stuff",
                    retriever=st.session_state.vectorstore.as_retriever(),
                    chain_type_kwargs={"prompt": st.session_state.PROMPT}
                )
                st.success("Website processed successfully!")

    if "qa_chain" in st.session_state:
        st.markdown("---")
        query = st.text_input("Ask a question")

        if st.button("Get Answer"):
            with st.spinner("Generating answer..."):
                answer = rag_pipeline(
                    query,
                    st.session_state.qa_chain,
                    st.session_state.vectorstore
                )
            st.success("Answer:")
            st.write(answer)

    st.sidebar.markdown("---")
    if st.sidebar.button("Reset App"):
        st.session_state.clear()
        st.experimental_rerun()


if __name__ == "__main__":
    main()
