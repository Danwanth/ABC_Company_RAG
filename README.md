# ABC Company RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot developed to answer questions from company documents. The system extracts text from uploaded PDF files, converts the content into vector embeddings, stores them in Pinecone, and retrieves relevant information to generate accurate responses using Gemini.

## Features

* PDF document ingestion
* Automatic text extraction
* Intelligent chunking
* Semantic embeddings using All-MiniLM-L6-v2
* Pinecone vector database integration
* Context-aware question answering
* Gemini-powered responses
* Streamlit user interface

## Architecture

PDF Upload
↓
Text Extraction
↓
Chunking
↓
All-MiniLM-L6-v2 Embeddings
↓
Pinecone
↓
Similarity Search
↓
Retrieved Context
↓
Gemini
↓
Answer Display

## Tech Stack

* Python
* Streamlit
* Pinecone
* Sentence Transformers
* Google Gemini
* PyPDF
* LangChain Text Splitters

## Installation

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```env
PINECONE_API_KEY=your_key
GEMINI_API_KEY=your_key
```

## Running

```bash
streamlit run app.py
```

## Project Workflow

1. Upload PDF documents.
2. Extract and preprocess text.
3. Split content into chunks.
4. Generate embeddings using All-MiniLM-L6-v2.
5. Store vectors in Pinecone.
6. Retrieve relevant chunks for user queries.
7. Generate grounded responses using Gemini.

## Author

Danwanth Yogesh
