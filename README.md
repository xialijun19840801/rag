# RAG (Retrieval Augmented Generation) System with Elasticsearch

A comprehensive RAG system that combines document processing, hybrid search, query expansion, reranking, and LLM-based summarization to provide accurate answers from your document corpus.

## Features

- **Document Processing**: Process PDF documents with automatic chunking and embedding generation
- **Hybrid Search**: Combines keyword-based (BM25) and vector-based (semantic) search using Elasticsearch
- **Query Expansion**: Generates multiple query variations using RAG Fusion and query decomposition
- **Smart Reranking**: Reranks results based on query relevance using an external reranking service
- **LLM Summarization**: Generates comprehensive answers using OpenAI models
- **Reciprocal Rank Fusion (RRF)**: Combines results from multiple search methods for better relevance
- **Interactive & Non-Interactive Modes**: Supports both interactive querying and command-line automation

## Architecture

The system consists of modular components:

- **DocumentProcessor**: Loads, chunks, and indexes PDF documents into Elasticsearch
- **IndexManager**: Manages Elasticsearch indices (create, delete, check existence)
- **EmbeddingService**: Generates text embeddings using an external embedding service
- **ElasticSearch**: Performs hybrid search (keyword + vector) with RRF
- **QueryFusion**: Generates query variations using RAG Fusion and query decomposition
- **ReRanker**: Reranks documents based on query relevance
- **GenerateResponse**: Orchestrates the full RAG pipeline
- **RAGApplication**: Main application class for interactive and non-interactive usage

## Prerequisites

- Python 3.8+
- Elasticsearch 7.x or 8.x (running on localhost:9200 or your configured URL)
- Access to embedding service (configured in `config.py`)
- Access to reranking service (configured in `config.py`)
- OpenAI API key (for query expansion and summarization)

## Installation

1. **Clone or download this repository**

2. **Create a virtual environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download NLTK data** (required for tokenization):
   ```bash
   python3 -m nltk.downloader punkt_tab
   ```

5. **Configure your services** in `config.py`:
   ```python
   # Elasticsearch configuration
   class ElasticConfig:
       url='http://username:password@localhost:9200'  # Update with your credentials
   
   # Service URLs
   EMBEDDING_URL="http://your-embedding-service:port/v1/emb"
   RERANK_URL="http://your-rerank-service:port/rerank"
   
   # OpenAI API key
   OPENAI_API_KEY = 'your-openai-api-key'
   ```

## Configuration

Edit `config.py` to configure:

- **Elasticsearch URL**: Update `ElasticConfig.url` with your Elasticsearch credentials
- **Embedding Service**: Set `EMBEDDING_URL` to your embedding service endpoint
- **Reranking Service**: Set `RERANK_URL` to your reranking service endpoint
- **OpenAI API Key**: Set `OPENAI_API_KEY` to your OpenAI API key

## Usage

### Interactive Mode

Run the application interactively:

```bash
python main_app.py
```

The application will:
1. Ask for file paths to process
2. Ask for an index name
3. Process and index the documents
4. Allow you to enter queries interactively
5. Generate and display responses
6. Clean up the index when you exit

### Non-Interactive Mode

Run with command-line arguments:

```bash
# Setup only (index documents)
python main_app.py --files test_pdf/document.pdf --index my_index

# Setup and query
python main_app.py --files test_pdf/document.pdf --index my_index --query "your question here"

# Keep index after exit (no cleanup)
python main_app.py --files test_pdf/document.pdf --index my_index --query "test" --no-cleanup
```

**Command-line options**:
- `--files` or `-f`: Space-separated file paths to process
- `--index` or `-i`: Elasticsearch index name
- `--query` or `-q`: Single query to process (non-interactive mode)
- `--no-interactive`: Disable interactive query loop
- `--no-cleanup`: Do not delete index on exit

### Programmatic Usage

You can also use the classes programmatically:

```python
from document_process import DocumentProcessor
from index import IndexManager
from generate_response import GenerateResponse

# Create index
index_manager = IndexManager()
index_manager.create_index('my_index')

# Process documents
processor = DocumentProcessor()
processor.process_pdf('my_index', 'path/to/document.pdf')

# Generate responses
generator = GenerateResponse(es_index='my_index')
result = generator.generate('your query here')
print(result['response'])
```

## Project Structure

```
rag/
├── config.py                 # Configuration (Elasticsearch, API keys, service URLs)
├── main_app.py              # Main application entry point
├── document_process.py      # PDF processing and indexing
├── index.py                 # Elasticsearch index management
├── embedding.py             # Embedding service integration
├── elastic_search.py        # Hybrid search implementation
├── query_regen.py           # Query expansion and fusion
├── reranker.py              # Document reranking
├── generate_response.py     # Full RAG pipeline orchestration
├── coreference_resolver.py  # Coreference resolution (optional)
├── requirements.txt         # Python dependencies
├── test_pdf/                # Sample PDF files for testing
└── README.md               # This file
```

## Testing Individual Components

Each module can be tested independently:

```bash
# Test document processing
python document_process.py

# Test search
python elastic_search.py

# Test reranking
python reranker.py

# Test response generation
python generate_response.py
```

## How It Works

1. **Document Processing**:
   - PDFs are loaded and split into chunks using token-based chunking
   - Each chunk is embedded using the embedding service
   - Chunks are indexed into Elasticsearch with their embeddings

2. **Query Processing**:
   - User query is expanded into multiple variations using:
     - Query decomposition (breaking complex queries into sub-queries)
     - RAG Fusion (generating alternative phrasings)
   - Similar queries are filtered out using sequence matching

3. **Search**:
   - Each query variation is searched using:
     - **Keyword search**: BM25-based matching with fuzzy matching
     - **Vector search**: Cosine similarity using embeddings
   - Results are combined using Reciprocal Rank Fusion (RRF)

4. **Reranking**:
   - Combined results are reranked by an external reranking service
   - Documents are sorted by relevance score

5. **Summarization**:
   - Top-ranked documents are summarized using an LLM
   - The response synthesizes information from multiple documents
   - Response includes citations to source documents

## Parameters

### Document Processing
- `chunk_size`: Maximum tokens per chunk (default: 1024)
- `chunk_overlap`: Overlap between chunks in tokens (default: 100)
- `batch_size`: Number of chunks to process per batch (default: 25)

### Search
- `rrf_k`: RRF parameter for combining results (default: 60)
- `max_results_per_query`: Maximum results per query variation (default: 20)

### Response Generation
- `similarity_threshold`: Threshold for filtering similar queries (default: 0.8)
- `top_k`: Number of top documents for summarization (default: 10)
- `model`: LLM model for summarization (default: "gpt-4o")
- `temperature`: Temperature for LLM responses (default: 0.7)

## Troubleshooting

### Elasticsearch Connection Issues
- Ensure Elasticsearch is running: `curl http://localhost:9200`
- Check credentials in `config.py`
- Verify network connectivity to Elasticsearch

### Embedding Service Issues
- Verify the embedding service URL is correct
- Check network connectivity to the embedding service
- Ensure the service is running and accessible

### OpenAI API Issues
- Verify your API key is correct in `config.py`
- Check your OpenAI account quota
- Ensure you have access to the specified model

### NLTK Data Missing
If you see errors about missing NLTK data:
```bash
python3 -m nltk.downloader punkt_tab
```

## Dependencies

- `openai`: OpenAI API client
- `elasticsearch`: Elasticsearch Python client
- `requests`: HTTP library for API calls
- `pymupdf`: PDF processing (PyMuPDF)
- `langchain_community`: LangChain document loaders
- `langchain`: LangChain text splitters
- `tiktoken`: Token counting for chunking
- `nltk`: Natural language processing

## License

This project is provided as-is for educational and research purposes.

## Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

## Support

For issues or questions, please check:
- Configuration in `config.py`
- Service connectivity (Elasticsearch, embedding service, reranking service)
- API key validity (OpenAI)
- Network connectivity to all services

## Example Workflow

```bash
# 1. Start Elasticsearch (if not already running)
# 2. Activate virtual environment
source venv/bin/activate

# 3. Process documents and query
python main_app.py \
  --files test_pdf/diapers_text_image.pdf \
  --index my_diaper_index \
  --query "which diapers brands do you recommend?" \
  --no-cleanup

# 4. Or use interactive mode
python main_app.py
```

## Notes

- The system requires all services (Elasticsearch, embedding service, reranking service) to be accessible
- Large documents are automatically chunked for better search performance
- The system uses hybrid search for better recall and precision
- Query expansion helps find relevant documents even with different phrasings
- Reranking improves the relevance of final results

