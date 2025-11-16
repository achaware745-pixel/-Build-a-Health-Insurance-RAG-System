import os
from dotenv import load_dotenv

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT", "gcp-starter")
PINECONE_INDEX_NAME = "health-insurance-rag"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_DIMENSION = 768  

LOCAL_EMBEDDING_MODEL = "all-mpnet-base-v2"  

TOP_K_RESULTS = 5
SIMILARITY_THRESHOLD = 0.4
MAX_OUTPUT_TOKENS = 2048
TEMPERATURE = 0.3