# Minimal RAG Microservice

A lightweight Retrieval-Augmented Generation (RAG) service built with FastAPI, Sentence Transformers, and Hugging Face Transformers.

## Features

- Document ingestion with automatic chunking and embedding
- Semantic search using cosine similarity
- Local LLM inference using GPT-2 (or other Hugging Face models)
- In-memory vector storage
- Query logging
- Interactive API documentation

## Prerequisites

- Python 3.10+
- pip package manager

## Quick Start

1) Clone the project:
   git clone <your-repo-url>
   cd windsurf-project

2) Install dependencies:
   pip install torch transformers sentence-transformers fastapi uvicorn

3) Start the server:
   python main.py

4) Access the UI at:
   http://localhost:8009/docs

## Code Overview

### Main Components

1. FastAPI Application:
   - Built on FastAPI for creating RESTful endpoints
   - Automatic API documentation via Swagger UI and ReDoc
   - Handles concurrent requests asynchronously

2. Document Processing:
   - Chunks large documents into smaller pieces using CHUNK_SIZE and CHUNK_OVERLAP
   - Generates embeddings using Sentence Transformers (sentence-transformers/all-MiniLM-L6-v2)

3. Language Model:
   - Uses GPT-2 by default for text generation
   - Can be easily swapped with other Hugging Face models
   - Runs locally on your machine

4. Endpoints:
   - POST /ingest: Add documents to the knowledge base
   - POST /query: Search and generate responses based on the stored documents

### Key Files

- main.py: Contains all the application logic, including:
  - FastAPI app setup
  - Document processing and embedding
  - API endpoint handlers
  - Model initialization

### Configuration

The following constants in main.py can be modified:

# Text Processing
CHUNK_SIZE = 400        # Size of each text chunk
CHUNK_OVERLAP = 50      # Overlap between chunks

# Models
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # Embedding model
model_name = "gpt2"  # Text generation model

## Example Usage

### 1. Ingesting Documents

To add documents to the knowledge base:

curl -X 'POST' \
  'http://localhost:8009/ingest' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
    "documents": [
      "Frankenstein is a novel by Mary Shelley about a scientist who creates life.",
      "The novel explores themes of ambition, responsibility, and the consequences of playing god."
    ]
  }'

### 2. Querying the Knowledge Base

To ask a question and get a response:

curl -X 'POST' \
  'http://localhost:8009/query' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
    "question": "What are the main themes of Frankenstein?",
    "top_k": 2
  }'

### 3. Expected Response

For the query above, you'll receive a response like:

{
  "answer": "The main themes of Frankenstein include the dangers of unchecked scientific ambition, the importance of taking responsibility for one's creations, and the consequences of playing god. The novel explores these themes through the story of Victor Frankenstein and his creation.",
  "sources": [
    {
      "text": "Frankenstein is a novel by Mary Shelley about a scientist who creates life.",
      "similarity": 0.85
    },
    {
      "text": "The novel explores themes of ambition, responsibility, and the consequences of playing god.",
      "similarity": 0.92
    }
  ]
}

### Using the Interactive Documentation

1. Go to http://localhost:8009/docs
2. Click on the endpoint you want to use (e.g., /ingest or /query)
3. Click "Try it out"
4. Enter your request body in JSON format
5. Click "Execute" to see the response

### Troubleshooting

- If you get a connection error, make sure the server is running
- Check that you're using the correct port (8009 by default)
- Ensure your JSON is properly formatted
- The first query might take longer as the model loads into memory
- If you encounter memory issues, try using a smaller model or reducing CHUNK_SIZE