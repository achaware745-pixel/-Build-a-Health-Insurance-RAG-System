# Health Insurance RAG System

A Retrieval-Augmented Generation (RAG) system for querying health insurance policy documents using natural language.

## Features

- **Multi-Document Support**: Upload multiple PDF policy documents
- **Smart Chunking**: Three chunking strategies (Fixed-size, Recursive, Semantic)
- **Semantic Search**: Powered by Gemini embeddings and Pinecone vector DB
- **Citation Support**: Every answer includes page numbers and sources
- **Hallucination Prevention**: Answers grounded in source documents only
- **Structured Responses**: Organized answers for complex queries
- **Chat Interface**: Interactive Q&A with conversation history

##  Architecture
```
PDF Upload → Text Extraction → Chunking → Embedding → Pinecone Vector DB
                ↓
    User Query → Query Enhancement → Retrieval → Gemini LLM → Answer with Citations
```

## Quick Start

### Prerequisites

1. **Gemini API Key**: Get from [Google AI Studio](https://makersuite.google.com/app/apikey)
2. **Pinecone API Key**: Get from [Pinecone](https://www.pinecone.io/)

### Installation
```bash
git clone <your-repo-url>
cd health-insurance-rag

python -m venv venv
source venv/bin/activate 

pip install -r requirements.txt

cp .env.example .env
```

### Run Locally
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

## Project Structure
```
health-insurance-rag/
├── app.py                 # Main Streamlit application
├── config.py              # Configuration settings
├── requirements.txt       # Python dependencies
├── .env                   # Environment variables (create this)
├── .env.example          # Template for environment variables
├── README.md             # This file
├── src/
│   ├── __init__.py
│   ├── pdf_processor.py   # PDF text extraction with page tracking
│   ├── chunking.py        # Three chunking strategies
│   ├── embeddings.py      # Gemini embedding generation
│   ├── vector_store.py    # Pinecone vector database operations
│   ├── retriever.py       # Query processing and retrieval
│   └── generator.py       # Answer generation with Gemini
└── evaluation.py          # Evaluation suite
```

## Configuration

Edit `config.py` to adjust:

- **Chunk size**: Default 1000 characters
- **Chunk overlap**: Default 200 characters
- **Top-K results**: Default 5 chunks
- **Temperature**: Default 0.3 for consistent answers
- **Similarity threshold**: Default 0.7

## Usage

1. **Upload Documents**: Click "Browse files" and upload one or more PDF policy documents
2. **Select Chunking Strategy**: Choose from:
   - **Recursive** (recommended): Splits on paragraph/sentence boundaries
   - **Fixed-size**: Simple fixed-character chunks
   - **Semantic**: Splits on semantic boundaries (paragraphs)
3. **Process**: Click "Process Documents" to index
4. **Ask Questions**: Type natural language questions in the chat

### Example Questions

- "What illnesses are excluded from OPD coverage?"
- "Is maternity covered? If yes, after what waiting period?"
- "What happens if I miss a premium payment?"
- "What is the maximum no-claim bonus?"
- "Are pre-existing diseases covered?"

## Deployment (Render)

### Deploy to Render

1. Push code to GitHub
2. Go to [Render Dashboard](https://dashboard.render.com/)
3. Click "New +" → "Web Service"
4. Connect your GitHub repository
5. Configure:
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `streamlit run app.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true`
6. Add environment variables:
   - `GEMINI_API_KEY`
   - `PINECONE_API_KEY`
7. Click "Create Web Service"

## Evaluation

Run the evaluation suite:
```bash
python evaluation.py
```

This will test:
- Retrieval precision
- Answer quality
- Hallucination rate
- Response latency

## Technologies Used

- **LLM**: Gemini Pro (Google)
- **Embeddings**: Gemini Embeddings (768 dimensions)
- **Vector DB**: Pinecone (serverless)
- **PDF Processing**: LlamaIndex, PyPDF2
- **Framework**: Streamlit
- **Deployment**: Render

## Security Notes

- Never commit `.env` file
- Keep API keys secure
- Use Render environment variables for production

## Troubleshooting

### Common Issues

**"Module not found" error**:
```bash
pip install -r requirements.txt
```

**API Key errors**:
- Check `.env` file exists
- Verify API keys are correct
- Restart the application

**Pinecone connection errors**:
- Check API key
- Verify index name
- Ensure free tier limits not exceeded

## Documentation

- [Gemini API Docs](https://ai.google.dev/docs)
- [Pinecone Docs](https://docs.pinecone.io/)
- [Streamlit Docs](https://docs.streamlit.io/)
- [LlamaIndex Docs](https://docs.llamaindex.ai/)

## License

MIT License

## Author

Your Name - AI/ML Assignment

---

Built withfor better health insurance understanding