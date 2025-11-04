from config import get_es


class IndexManager:
    """Class for managing Elasticsearch indices (create, delete, etc.)."""
    
    def __init__(self, es=None, vector_dims=1024, similarity='cosine'):
        """
        Initialize the IndexManager.
        
        Args:
            es: Optional Elasticsearch client. If None, will get from config.
            vector_dims (int): Dimensions for the dense vector field (default: 1024).
            similarity (str): Similarity metric for vector search (default: 'cosine').
        """
        self.es = es if es is not None else get_es()
        self.vector_dims = vector_dims
        self.similarity = similarity
    
    def create_index(self, index_name, additional_fields=None):
        """
        Create an Elasticsearch index with text and vector field mappings.
        
        Args:
            index_name (str): Name of the index to create.
            additional_fields (dict, optional): Additional fields to add to the mappings.
        
        Returns:
            bool: True if successful, False otherwise.
        """
        mappings = {
            "properties": {
                "text": {
                    "type": "text"
                }, 
                "vector": {
                    "type": "dense_vector",
                    "dims": self.vector_dims,
                    "index": True,
                    "similarity": self.similarity
                }
            }
        }
        
        # Add additional fields if provided
        if additional_fields:
            mappings["properties"].update(additional_fields)
        
        # Create elastic index
        try:
            self.es.indices.create(index=index_name, mappings=mappings)
            print(f'[Create Vector DB] {index_name} created')
            return True
        except Exception as e:
            print(f'Create Vector DB Exception: {e}')
            return False
    
    def delete_index(self, index_name):
        """
        Delete an Elasticsearch index.
        
        Args:
            index_name (str): Name of the index to delete.
        
        Returns:
            bool: True if successful, False otherwise.
        """
        try:
            self.es.indices.delete(index=index_name)
            print(f'[Delete Vector DB] {index_name} deleted')
            return True
        except Exception as e:
            print(f'Delete Vector DB Exception: {e}')
            return False
    
    def index_exists(self, index_name):
        """
        Check if an index exists.
        
        Args:
            index_name (str): Name of the index to check.
        
        Returns:
            bool: True if index exists, False otherwise.
        """
        return self.es.indices.exists(index=index_name)
    
    def get_index_mappings(self, index_name):
        """
        Get the mappings of an index.
        
        Args:
            index_name (str): Name of the index.
        
        Returns:
            dict: Index mappings, or None if index doesn't exist.
        """
        try:
            response = self.es.indices.get_mapping(index=index_name)
            return response[index_name]['mappings']
        except Exception as e:
            print(f'Get mappings Exception: {e}')
            return None


# Backward compatibility: keep the functions for existing code
def create_elastic_index(index_name, dims=1024, type='dense_vector', similarity='cosine', filter_fields=None):
    """
    Backward compatibility wrapper function.
    
    Args:
        index_name (str): Name of the index to create.
        dims (int): Vector dimensions (default: 1024).
        type (str): Vector type (default: 'dense_vector') - not used, kept for compatibility.
        similarity (str): Similarity metric (default: 'cosine').
        filter_fields (list, optional): Filter fields - not used, kept for compatibility.
    
    Returns:
        bool: True if successful, False otherwise.
    """
    manager = IndexManager(vector_dims=dims, similarity=similarity)
    return manager.create_index(index_name)


def delete_elastic_index(index_name):
    """
    Backward compatibility wrapper function.
    
    Args:
        index_name (str): Name of the index to delete.
    
    Returns:
        bool: True if successful, False otherwise.
    """
    manager = IndexManager()
    return manager.delete_index(index_name)


if __name__ == '__main__':
    manager = IndexManager()
    manager.create_index('xiaxia_diaper_index_text')
    manager.create_index('xiaxia_diaper_index_images')
    manager.create_index('xiaxia_diaper_index_tables')
    # manager.delete_index('test')
