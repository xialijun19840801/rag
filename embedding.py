from config import EMBEDDING_URL
import requests
import time
import traceback


class EmbeddingService:
    """Class for generating embeddings using the embedding service."""
    
    def __init__(self, embedding_url=None):
        """
        Initialize the EmbeddingService.
        
        Args:
            embedding_url (str, optional): URL of the embedding service. 
                                         If None, uses EMBEDDING_URL from config.
        """
        self.embedding_url = embedding_url if embedding_url is not None else EMBEDDING_URL
        self.headers = {"Content-Type": "application/json"}
    
    def embed(self, inputs):
        """
        Get embeddings from the embedding service.
        
        Args:
            inputs (list): List of text strings to embed.
            
        Returns:
            list: List of embedding vectors.
        """
        data = {"texts": inputs}
        
        response = requests.post(self.embedding_url, headers=self.headers, json=data)
        
        result = response.json()
        return result['data']['text_vectors']
    
    def embed_text(self, text):
        """
        Get embedding for a single text string.
        
        Args:
            text (str): Text string to embed.
            
        Returns:
            list: Embedding vector for the text.
        """
        return self.embed([text])[0]
    
    def embed_batch(self, texts, batch_size=None):
        """
        Get embeddings for multiple texts, optionally in batches.
        
        Args:
            texts (list): List of text strings to embed.
            batch_size (int, optional): If provided, process texts in batches of this size.
            
        Returns:
            list: List of embedding vectors.
        """
        if batch_size is None:
            return self.embed(texts)
        
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embeddings = self.embed(batch)
            all_embeddings.extend(embeddings)
        return all_embeddings

