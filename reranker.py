from config import RERANK_URL
import requests


class ReRanker:
    """Class for reranking documents based on query relevance."""

    def __init__(self, rerank_url=None):
        """
        Initialize the ReRanker class.

        Args:
            rerank_url (str, optional): URL of the rerank service. 
                                       If None, uses RERANK_URL from config.
        """
        self.rerank_url = rerank_url if rerank_url is not None else RERANK_URL

    def rerank(self, query, result_doc):
        """
        Rerank documents based on their relevance to the query.

        Args:
            query (str): The search query.
            result_doc (list): List of documents to rerank. Each document should be a dict
                              with at least a 'text' key.

        Returns:
            list: Reranked list of documents with 'score' field added, sorted by score
                  in descending order (highest scores first).
        """
        # Extract document texts for reranking
        documents = [doc['text'] for doc in result_doc]

        # Call rerank service
        res = requests.post(
            self.rerank_url,
            json={"query": query, "documents": documents}
        ).json()

        # Add scores and sort if reranking was successful
        if res and 'scores' in res and len(res['scores']) == len(result_doc):
            for idx, doc in enumerate(result_doc):
                result_doc[idx]['score'] = res['scores'][idx]

            # Sort documents by rerank score in descending order (highest scores first)
            result_doc.sort(key=lambda x: x['score'], reverse=True)

        return result_doc


if __name__ == '__main__':
    from elastic_search import ElasticSearch
    
    query = 'which diapers brands do you recommend?'
    es_index = 'diapers_test_index_4'
    
    print("Testing ReRanker class...")
    print(f"Query: '{query}'")
    print(f"Index: {es_index}\n")
    
    # First, get initial search results
    print("Step 1: Getting initial search results from ElasticSearch...")
    elastic_search = ElasticSearch()
    result_doc = elastic_search.search(query, es_index)
    print(f"Found {len(result_doc)} initial results\n")
    
    # Show top 3 initial results
    print("=== Top 3 Initial Results (before reranking) ===")
    for idx, doc in enumerate(result_doc[:3], 1):
        print(f"\n{idx}. Rank: {doc.get('rank', 'N/A')}")
        print(f"   Text: {doc['text'][:150]}{'...' if len(doc['text']) > 150 else ''}")
    
    # Now rerank the results
    print("\n\nStep 2: Reranking results using ReRanker...")
    reranker = ReRanker()
    
    # Make a copy to preserve original order
    result_doc_copy = [doc.copy() for doc in result_doc]
    
    reranked_results = reranker.rerank(query, result_doc_copy)
    
    print(f"Reranked {len(reranked_results)} results\n")
    
    # Show top 3 reranked results
    print("=== Top 3 Reranked Results (after reranking) ===")
    for idx, doc in enumerate(reranked_results[:3], 1):
        print(f"\n{idx}. ", end="")
        if isinstance(doc.get('score'), (int, float)):
            print(f"Rerank Score: {doc['score']:.4f}")
        else:
            print(f"Rerank Score: {doc.get('score', 'N/A')}")
        print(f"   Original Rank: {doc.get('rank', 'N/A')}")
        print(f"   Text: {doc['text'][:150]}{'...' if len(doc['text']) > 150 else ''}")
    
    print("\n✓ ReRanker test completed successfully!")