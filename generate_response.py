from openai import OpenAI
from config import OPENAI_API_KEY
from query_regen import QueryFusion
from elastic_search import ElasticSearch
from reranker import ReRanker


class GenerateResponse:
    """Class for generating responses using RAG pipeline with query fusion, search, reranking, and summarization."""

    def __init__(self, es_index, query_fusion=None, elastic_search=None, reranker=None, 
                 api_key=None, model="gpt-4o", temperature=0.7, max_results_per_query=20):
        """
        Initialize the GenerateResponse class.

        Args:
            es_index (str): The Elasticsearch index name to search.
            query_fusion (QueryFusion, optional): QueryFusion instance. If None, creates a new one.
            elastic_search (ElasticSearch, optional): ElasticSearch instance. If None, creates a new one.
            reranker (ReRanker, optional): ReRanker instance. If None, creates a new one.
            api_key (str, optional): OpenAI API key. If None, uses OPENAI_API_KEY from config.
            model (str): Model to use for summarization (default: "gemma-2b").
            temperature (float): Temperature for model response (default: 0.7).
            max_results_per_query (int): Maximum number of results to retrieve per query variation (default: 20).
        """
        self.es_index = es_index
        self.query_fusion = query_fusion if query_fusion is not None else QueryFusion()
        self.elastic_search = elastic_search if elastic_search is not None else ElasticSearch()
        self.reranker = reranker if reranker is not None else ReRanker()
        self.api_key = api_key if api_key is not None else OPENAI_API_KEY
        self.model = model
        self.temperature = temperature
        self.max_results_per_query = max_results_per_query
        self.client = None

    def _get_client(self):
        """Get or create OpenAI client."""
        if self.client is None:
            self.client = OpenAI(api_key=self.api_key)
        return self.client

    def _deduplicate_results(self, all_results):
        """
        Deduplicate results based on document ID.

        Args:
            all_results (list): List of document dictionaries.

        Returns:
            list: Deduplicated list of documents.
        """
        seen_ids = set()
        unique_results = []
        for doc in all_results:
            doc_id = doc.get('id')
            if doc_id and doc_id not in seen_ids:
                seen_ids.add(doc_id)
                unique_results.append(doc)
        return unique_results

    def _search_all_queries(self, query_variations):
        """
        Search for all query variations and combine results.

        Args:
            query_variations (list): List of query strings to search.

        Returns:
            list: Combined list of search results from all queries.
        """
        all_results = []
        for query in query_variations:
            results = self.elastic_search.search(query, self.es_index)
            # Limit results per query
            all_results.extend(results[:self.max_results_per_query])
        
        # Deduplicate results
        return self._deduplicate_results(all_results)

    def _summarize_results(self, query, documents):
        """
        Summarize search results using LLM prompt engineering.

        Args:
            query (str): The original query.
            documents (list): List of retrieved and reranked documents.

        Returns:
            str: Summarized response based on the documents.
        """
        # Prepare document context
        doc_texts = []
        for i, doc in enumerate(documents[:10], 1):  # Use top 10 documents for summarization
            text = doc.get('text', '')
            score = doc.get('score', 'N/A')
            doc_texts.append(f"Document {i} (Score: {score}):\n{text}\n")

        context = "\n".join(doc_texts)

        prompt = f"""You are a helpful assistant that provides accurate answers based on the provided context documents.

User Query: {query}

Context Documents:
{context}

Please provide a comprehensive answer to the user's query based on the context documents above. 
- If the context documents contain relevant information, synthesize it into a clear and coherent answer.
- If the context documents don't contain enough information to answer the query, please say so.
- Cite specific information from the documents when relevant.
- Be concise but thorough.

Answer:"""

        try:
            client = self._get_client()
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that provides accurate answers based on provided context documents."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_completion_tokens=1000
            )
            result = response.choices[0].message.content
            if not result:
                return "I apologize, but I received an empty response from the model."
            return result
        except Exception as e:
            print(f"Error calling OpenAI API for summarization: {e}")
            return "I apologize, but I encountered an error while generating the response."

    def generate(self, query, similarity_threshold=0.8, top_k=10):
        """
        Generate a response to a query using the full RAG pipeline.

        This method:
        1. Generates query variations using QueryFusion
        2. Searches Elasticsearch for each query variation
        3. Reranks the combined results
        4. Summarizes the top results using LLM

        Args:
            query (str): The original user query.
            similarity_threshold (float): Threshold for query similarity filtering (default: 0.8).
            top_k (int): Number of top documents to use for summarization (default: 10).

        Returns:
            dict: Dictionary containing:
                - 'response' (str): The generated response
                - 'query_variations' (list): List of query variations used
                - 'num_results' (int): Number of documents retrieved
                - 'top_documents' (list): Top documents used for summarization
        """
        # Step 1: Generate query variations
        query_variations = self.query_fusion.generate_query_variations(query, similarity_threshold)
        print(f"Generated {len(query_variations)} query variations: {query_variations}")

        # Step 2: Search for all query variations
        all_results = self._search_all_queries(query_variations)
        print(f"Retrieved {len(all_results)} documents from search")

        if not all_results:
            return {
                'response': "I couldn't find any relevant documents to answer your query.",
                'query_variations': query_variations,
                'num_results': 0,
                'top_documents': []
            }

        # Step 3: Rerank the results
        reranked_results = self.reranker.rerank(query, all_results)
        print(f"Reranked {len(reranked_results)} documents")

        # Step 4: Summarize the top results
        top_documents = reranked_results[:top_k]
        response = self._summarize_results(query, top_documents)

        return {
            'response': response,
            'query_variations': query_variations,
            'num_results': len(reranked_results),
            'top_documents': top_documents
        }

if __name__ == '__main__':
    print("="*60)
    print("Testing GenerateResponse class")
    print("="*60)
    
    query = 'which diapers brands do you recommend?'
    es_index = 'diapers_test_index_4'
    
    print(f"\nQuery: '{query}'")
    print(f"Index: {es_index}\n")
    
    generate_response = GenerateResponse(es_index=es_index)
    
    print("Generating response using full RAG pipeline...")
    print("-" * 60)
    
    result = generate_response.generate(query, similarity_threshold=0.8, top_k=10)
    
    print("\n" + "="*60)
    print("RESPONSE:")
    print("="*60)
    print(result['response'])
    print("\n" + "-"*60)
    print(f"Query variations used: {len(result['query_variations'])}")
    print(f"Total documents retrieved: {result['num_results']}")
    print(f"Top documents used for summarization: {len(result['top_documents'])}")
    print("-"*60)
    
    if result['query_variations']:
        print("\nQuery Variations:")
        for i, qv in enumerate(result['query_variations'], 1):
            print(f"  {i}. {qv}")
    
    print("\n✓ Test completed successfully!")