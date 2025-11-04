from elasticsearch import Elasticsearch
import time

class ElasticConfig:
    url='http://elastic:zmAA5u5E@localhost:9200'
    
    
def get_es():
    while True:
        try:    
            es = Elasticsearch([ElasticConfig.url]) 
            return es
        except:
            print('ElasticSearch conn failed, retry')
            time.sleep(3)
            
EMBEDDING_URL="http://test.2brain.cn:9800/v1/emb"
RERANK_URL="http://test.2brain.cn:2260/rerank"
IMAGE_MODEL_URL='http://test.2brain.cn:23333/v1'
OPENAI_API_KEY = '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'
