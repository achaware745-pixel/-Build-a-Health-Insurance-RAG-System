from pinecone import Pinecone, ServerlessSpec
from typing import List, Dict
import config
import time

class PineconeVectorStore:
    """Manage Pinecone vector database operations"""
    
    def __init__(self):
        self.pc = Pinecone(api_key=config.PINECONE_API_KEY)
        self.index_name = config.PINECONE_INDEX_NAME
        self.index = None
        self._initialize_index()
    
    def _initialize_index(self):
        """Create or connect to Pinecone index"""
        try:
            if self.index_name not in self.pc.list_indexes().names():
                self.pc.create_index(
                    name=self.index_name,
                    dimension=config.EMBEDDING_DIMENSION,
                    metric='cosine',
                    spec=ServerlessSpec(
                        cloud='aws',
                        region='us-east-1'
                    )
                )
                time.sleep(5)
            
            self.index = self.pc.Index(self.index_name)
            print(f"Connected to Pinecone index: {self.index_name}")
            
        except Exception as e:
            print(f"Error initializing Pinecone: {str(e)}")
    
    def upsert_chunks(self, chunks: List[Dict], embeddings: List[List[float]]):
        """
        Upload chunks with their embeddings to Pinecone
        
        Args:
            chunks: List of chunk dictionaries
            embeddings: List of embedding vectors
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must have same length")
        
        vectors = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            vector = {
                'id': chunk['chunk_id'],
                'values': embedding,
                'metadata': {
                    'text': chunk['text'][:1000], 
                    'page': chunk['page'],
                    'source': chunk['source'],
                    'chunk_index': chunk['chunk_index'],
                    'strategy': chunk['strategy']
                }
            }
            vectors.append(vector)
        
        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            self.index.upsert(vectors=batch)
            print(f"Upserted {min(i + batch_size, len(vectors))}/{len(vectors)} vectors")
        
        print(f"Successfully uploaded {len(vectors)} vectors to Pinecone")
    
    def search(self, query_embedding: List[float], 
               top_k: int = config.TOP_K_RESULTS) -> List[Dict]:
        """
        Search for similar chunks using query embedding
        
        Returns:
            List of matched chunks with scores
        """
        if not query_embedding:
            print("Error: Empty query embedding provided")
            return []
            
        if not hasattr(self, 'index') or self.index is None:
            print("Error: Pinecone index not initialized")
            self._initialize_index()
            if not hasattr(self, 'index') or self.index is None:
                return []
        
        try:
            print(f"Searching index {self.index_name} with top_k={top_k}")
            results = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True
            )
            
            matches = []
            if 'matches' in results and results['matches']:
                for match in results['matches']:
                    try:
                        matches.append({
                            'chunk_id': match.id,
                            'score': match.score,
                            'text': match.metadata.get('text', ''),
                            'page': match.metadata.get('page', 0),
                            'source': match.metadata.get('source', 'unknown'),
                            'chunk_index': match.metadata.get('chunk_index', 0)
                        })
                    except Exception as e:
                        print(f"Error processing match: {str(e)}")
                        continue
            else:
                print("No matches found in search results")
            
            print(f"Found {len(matches)} matches")
            return matches
            
        except Exception as e:
            print(f"Error searching Pinecone: {str(e)}")
            return []
    
    def delete_all(self):
        """Delete all vectors from index"""
        try:
            self.index.delete(delete_all=True)
            print("Deleted all vectors from index")
        except Exception as e:
            print(f"Error deleting vectors: {str(e)}")
    
    def get_stats(self):
        """Get index statistics"""
        try:
            stats = self.index.describe_index_stats()
            return stats
        except Exception as e:
            print(f"Error getting stats: {str(e)}")
            return None