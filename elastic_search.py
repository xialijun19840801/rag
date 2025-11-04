from config import get_es
from embedding import EmbeddingService
import re
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


class ElasticSearch:
    """Class for performing hybrid search (keyword + vector) on Elasticsearch."""
    
    def __init__(self, es=None, rrf_k=60, embedding_service=None):
        """
        Initialize the ElasticSearch class.
        
        Args:
            es: Optional Elasticsearch client. If None, will get from config.
            rrf_k (int): Parameter k for Reciprocal Rank Fusion (default: 60).
            embedding_service: Optional EmbeddingService instance. If None, creates a new one.
        """
        self.es = es if es is not None else get_es()
        self.rrf_k = rrf_k
        self.embedding_service = embedding_service if embedding_service is not None else EmbeddingService()
        self.english_stop_words = set(stopwords.words('english'))
        self.timestamp_pattern = re.compile(r'\d{2}:\d{2}\.\d{3} --> \d{2}:\d{2}\.\d{3}')
    
    def _get_keyword(self, query):
        """
        Extracts keywords from a query by removing common English stop words 
        and punctuation.
        
        Args:
            query (str): The input text string (e.g., a search query).
            
        Returns:
            list: A list of relevant keywords (strings) in lowercase.
        """
        # Tokenize the query
        tokens = word_tokenize(query)
        
        # Filter and normalize tokens
        keywords = []
        for word in tokens:
            # Convert to lowercase
            word_lower = word.lower()
            
            # Check if the word is NOT a stop word AND NOT punctuation
            if word_lower not in self.english_stop_words and word_lower not in string.punctuation:
                keywords.append(word_lower)
                
        return keywords
    
    def _hybrid_search_rrf(self, keyword_hits, vector_hits, k=None):
        """
        Combine keyword and vector search results using Reciprocal Rank Fusion (RRF).
        
        Args:
            keyword_hits (list): List of keyword search results.
            vector_hits (list): List of vector search results.
            k (int, optional): RRF parameter. If None, uses self.rrf_k.
            
        Returns:
            list: Combined and ranked results.
        """
        if k is None:
            k = self.rrf_k
            
        # Initialize score dictionary
        scores = {}
        
        # Process keyword hits
        for hit in keyword_hits:
            doc_id = hit['id']
            if doc_id not in scores:
                scores[doc_id] = {'score': 0, 'text': hit['text'], 'id': doc_id, 'file_id': hit['file_id'],'image_id':hit['image_id'],'metadata':hit['metadata']}
            scores[doc_id]['score'] += 1 / (k + hit['rank'])
        
        # Process vector hits
        for hit in vector_hits:
            doc_id = hit['id']
            if doc_id not in scores:
                scores[doc_id] = {'score': 0, 'text': hit['text'], 'id': doc_id, 'file_id': hit['file_id'],'image_id':hit['image_id'],'metadata':hit['metadata']}
            scores[doc_id]['score'] += 1 / (k + hit['rank'])
        
        # Sort documents by their RRF score and assign ranks
        ranked_docs = sorted(scores.values(), key=lambda x: x['score'], reverse=True)

        # Removing the timestamps
        for _, doc in enumerate(ranked_docs):
            doc['text'] = re.sub(self.timestamp_pattern, '', doc['text'])    
            
        # Format the final list of results                      #去除image标签
        final_results = [{'id': doc['id'], 'text': doc['text'], 'file_id': doc['file_id'],'image_id':doc['image_id'], 'metadata':doc['metadata'],'rank': idx + 1} for idx, doc in enumerate(ranked_docs)]
        return final_results
    
    def search(self, text, es_index):
        """
        Perform hybrid search (keyword + vector) on Elasticsearch.
        
        Args:
            text (str): The search query text.
            es_index (str): The Elasticsearch index name to search.
            
        Returns:
            list: Combined search results ranked by RRF.
        """
        key_words = self._get_keyword(text)

        keyword_query = {
            "bool": {
                "should": [
                    {"match": {"text": {"query": keyword, "fuzziness": "AUTO"}}} for keyword in key_words
                ],
                "minimum_should_match": 1
            }
        }
        res_keyword = self.es.search(index=es_index, query=keyword_query)
        keyword_hits = [{'id': hit['_id'], 'text': hit['_source'].get('text'), 
                         'file_id': hit['_source'].get('file_id'), 'image_id': hit['_source'].get('image_id'), 'metadata':hit['_source'].get('metadata'),
                         'rank': idx + 1} for idx, hit in enumerate(res_keyword['hits']['hits'])]

        embedding = self.embedding_service.embed([text])
        vector_query = {
            "bool": {
                "must": [{"match_all": {}}],
                "should": [
                    {"script_score": {
                        "query": {"match_all": {}},
                        "script": {
                            "source": "cosineSimilarity(params.queryVector, 'vector') + 1.0",
                            "params": {"queryVector": embedding[0]}
                        }
                    }}
                ]
            }
        }
        res_vector = self.es.search(index=es_index, query=vector_query)
        
        vector_hits = [{'id': hit['_id'], 'text': hit['_source'].get('text'), 
                        'file_id': hit['_source'].get('file_id'),'image_id': hit['_source'].get('image_id'), 'metadata':hit['_source'].get('metadata'),
                        'rank': idx + 1} for idx, hit in enumerate(res_vector['hits']['hits'])]
        
        combined_results = self._hybrid_search_rrf(keyword_hits, vector_hits)
        return combined_results


if __name__ == '__main__':
    query = 'which diapers brands do you recommend?'
    es_index = 'diapers_test_index_4'
    elastic_search = ElasticSearch()
    
    print(f"Testing ElasticSearch with query: '{query}'")
    print(f"Index: {es_index}")
    print("\nPerforming hybrid search...")
    
    results = elastic_search.search(query, es_index)
    print(results)

