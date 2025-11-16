from typing import List
import config
import time
from sentence_transformers import SentenceTransformer
import torch

class LocalEmbeddings:
    """Generate embeddings using a local sentence transformer model"""
    
    def __init__(self, model_name: str = None):
        """
        Initialize with a local sentence transformer model
        
        Args:
            model_name: Optional name of the sentence transformer model to use. 
                      If not provided, uses the model from config.LOCAL_EMBEDDING_MODEL
        """
        self.model_name = model_name or config.LOCAL_EMBEDDING_MODEL
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Loading {self.model_name} on {self.device}...")
        self.model = SentenceTransformer(self.model_name, device=self.device)
        print(f"Model {self.model_name} loaded successfully")
    
    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text"""
        try:
            return self.model.encode([text], convert_to_tensor=False, show_progress_bar=False)[0].tolist()
        except Exception as e:
            print(f"Error generating embedding: {str(e)}")
            raise
    
    def generate_embeddings_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in batches
        
        Args:
            texts: List of text strings
            batch_size: Number of texts to process at once (higher is faster but uses more memory)
            
        Returns:
            List of embeddings
        """
        try:
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=True,
                convert_to_tensor=False
            )
            return embeddings.tolist()
        except Exception as e:
            print(f"Error generating embeddings batch: {str(e)}")
            raise
    
    def generate_query_embedding(self, query: str) -> List[float]:
        """Generate embedding for search query"""
        return self.generate_embedding(query)