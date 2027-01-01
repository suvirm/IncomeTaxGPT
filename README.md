# IncomeTaxGPT (2023)

A **Retrieval-Augmented Generation (RAG)** implementation for **Indian Income Tax**, built in 2023 as an educational reference for students learning how to build domain-specific legal/tax Q&A systems with LangChain, FAISS, and Streamlit.

> Developed by Suvir Misra, IRS (IT)

## Overview

IncomeTaxGPT answers user questions on Indian Income Tax laws by retrieving relevant passages from a pre-indexed local FAISS vector store (`db_faiss_IncomeTax`) and passing them as context to an LLM (`gpt-3.5-turbo`, with an optional `Cohere` `command-nightly` configuration).

## How the RAG Pipeline Works

1. **Embeddings & Vector Store (`db_faiss_IncomeTax`):**
   - Uses `HuggingFaceEmbeddings` with the `all-MiniLM-L6-v2` sentence-transformer model.
   - Loads the pre-built FAISS index (`db_faiss_IncomeTax/index.faiss` and `db_faiss_IncomeTax/index.pkl`) via `FAISS.load_local(...)`.
2. **Retriever:**
   - Wraps the FAISS store as a retriever (`dbFaiss.as_retriever(search_kwargs={"k": 6})`) to fetch the top 6 most relevant document chunks for a query.
3. **Question Answering Chain (`RetrievalQA`):**
   - Combines the retrieved chunks using LangChain's `RetrievalQA.from_chain_type(..., chain_type='stuff', return_source_documents=True)` and queries `ChatOpenAI(model_name="gpt-3.5-turbo")`.
4. **Web Interface (`Streamlit`):**
   - Provides a simple Streamlit UI (`IncomeTaxGPT.py`) with a query text area (up to 800 characters) and form submission to display the generated answer.

## Project Structure

```text
IncomeTaxGPT/
├── IncomeTaxGPT.py              # Streamlit app & LangChain RetrievalQA pipeline
├── requirements.txt             # Python dependencies
├── db_faiss_IncomeTax/
│   ├── index.faiss              # Pre-built FAISS vector index (~15.3 MB)
│   └── index.pkl                # Serialized document store & metadata (~4.9 MB)
└── .streamlit/
    └── config.toml              # Streamlit UI theme configuration
```

## Running Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(If you do not have an NVIDIA GPU, replace `FAISS-gpu` with `faiss-cpu`.)*

2. **Set your API key:**
   ```bash
   # PowerShell
   $env:OPENAI_API_KEY="your-openai-api-key"
   ```
   *(Or set `COHERE_API_KEY` if switching to the commented `Cohere` LLM line in `IncomeTaxGPT.py`.)*

3. **Start the Streamlit app:**
   ```bash
   streamlit run IncomeTaxGPT.py
   ```

## Educational Notes (2023 Stack)

- Built using the 2023 LangChain `RetrievalQA` pattern (`stuff` chain type + `FAISS.load_local`).
- Newer versions of `langchain-community` may require `allow_dangerous_deserialization=True` when calling `FAISS.load_local` with pickle files.
- Always keep API keys in environment variables or `.streamlit/secrets.toml` rather than committing them to source control.
