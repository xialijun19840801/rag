from config import get_es
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from embedding import EmbeddingService
import time
import tiktoken


class DocumentProcessor:
    """Class for processing PDF documents and indexing them into Elasticsearch."""
    
    def __init__(self, es=None, embedding_service=None):
        """
        Initialize the DocumentProcessor.
        
        Args:
            es: Optional Elasticsearch client. If None, will get from config.
            embedding_service: Optional EmbeddingService instance. If None, creates a new one.
        """
        self.es = es if es is not None else get_es()
        self.embedding_service = embedding_service if embedding_service is not None else EmbeddingService()
        self.encoding = tiktoken.get_encoding('cl100k_base')
    
    def num_tokens_from_string(self, string):
        """
        Calculate the number of tokens in a string.
        
        Args:
            string (str): The input string to count tokens for.
            
        Returns:
            int: Number of tokens in the string.
        """
        num_tokens = len(self.encoding.encode(string))
        return num_tokens
    
    def process_pdf(self, es_index, file_path, batch_size=25, chunk_size=1024, chunk_overlap=100):
        """
        Process a PDF file: load, chunk, embed, and index into Elasticsearch.
        
        Args:
            es_index (str): The Elasticsearch index name to index documents into.
            file_path (str): Path to the PDF file to process.
            batch_size (int): Number of chunks to process in each batch (default: 25).
            chunk_size (int): Maximum chunk size in tokens (default: 1024).
            chunk_overlap (int): Overlap between chunks in tokens (default: 100).
        """
        loader = PyMuPDFLoader(file_path)  # If error occurs, use PyMuPDFLoader to process PDF files
        pages = loader.load()

        textsplit = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, 
            chunk_overlap=chunk_overlap, 
            length_function=self.num_tokens_from_string
        )
        chunks = textsplit.split_documents(pages)
        batch = []
        
        for i, chunk in enumerate(chunks):  # Collect 25 chunks per batch to send to embedding model, increase speed
            print('-----------------------------------------------------------')
            print(chunk)
            batch.append(chunk)
            print('batch length: ', len(batch))
            
            if len(batch) == batch_size or i == len(chunks) - 1: 
                embeddings = self.embedding_service.embed([b.page_content for b in batch])
                for j, pc in enumerate(batch):
                    body = {
                        'text': pc.page_content,
                        'vector': embeddings[j],
                    }
                    retry = 0
                    while retry <= 5:
                        try:
                            # print(body)
                            self.es.index(index=es_index, body=body)  # Write to elastic
                            break
                        except Exception as e:
                            print(f'[Elastic Error] {str(e)} retry')
                            retry += 1
                            time.sleep(1)
                print('clean batch -----------------------------------------------------------')
                batch = []


# Backward compatibility: keep the function for existing code
def process_pdf(es_index, file_path):
    """
    Backward compatibility wrapper function.
    
    Args:
        es_index (str): The Elasticsearch index name.
        file_path (str): Path to the PDF file.
    """
    processor = DocumentProcessor()
    processor.process_pdf(es_index, file_path)


if __name__ == '__main__':
    processor = DocumentProcessor()
    processor.process_pdf('xiaxia_diaper_index_text', 'test_pdf/diapers_text_image.pdf')
