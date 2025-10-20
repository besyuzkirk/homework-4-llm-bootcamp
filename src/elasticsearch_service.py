from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk
from typing import List, Dict, Optional, Tuple
import logging
import json
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ElasticSearchService:
    
    def __init__(self, host: str = "localhost", port: int = 9200, index_name: str = "semantic_search"):
        self.host = host
        self.port = port
        self.index_name = index_name
        
        self.es = Elasticsearch(
            f"http://{host}:{port}",
            timeout=30,
            max_retries=10,
            retry_on_timeout=True
        )
        
        self._test_connection()
        
        self._create_index()
    
    def _test_connection(self):
        try:
            info = self.es.info()
            logger.info(f"ElasticSearch bağlantısı başarılı: {info['version']['number']}")
        except Exception as e:
            logger.error(f"ElasticSearch bağlantı hatası: {str(e)}")
            raise
    
    def _create_index(self):
        index_mapping = {
            "mappings": {
                "properties": {
                    "chunk_id": {
                        "type": "keyword"
                    },
                    "filename": {
                        "type": "keyword"
                    },
                    "file_path": {
                        "type": "keyword"
                    },
                    "text": {
                        "type": "text",
                        "analyzer": "standard"
                    },
                    "chunk_index": {
                        "type": "integer"
                    },
                    "total_chunks": {
                        "type": "integer"
                    },
                    "embedding": {
                        "type": "dense_vector",
                        "dims": 384,
                        "index": True,
                        "similarity": "cosine"
                    }
                }
            },
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0
            }
        }
        
        try:
            if self.es.indices.exists(index=self.index_name):
                logger.info(f"Index zaten mevcut: {self.index_name}")
            else:
                self.es.indices.create(index=self.index_name, body=index_mapping)
                logger.info(f"Index oluşturuldu: {self.index_name}")
                
        except Exception as e:
            logger.error(f"Index oluşturma hatası: {str(e)}")
            raise
    
    def index_documents(self, documents: List[Dict]) -> bool:
        if not documents:
            logger.warning("Eklenecek belge bulunamadı")
            return False
        
        try:
            actions = []
            for doc in documents:
                action = {
                    "_index": self.index_name,
                    "_id": doc.get('chunk_id'),
                    "_source": doc
                }
                actions.append(action)
            
            success_count, failed_items = bulk(self.es, actions, chunk_size=100)
            
            logger.info(f"Başarıyla eklenen belge sayısı: {success_count}")
            if failed_items:
                logger.warning(f"Başarısız olan belge sayısı: {len(failed_items)}")
            
            return success_count > 0
            
        except Exception as e:
            logger.error(f"Belge ekleme hatası: {str(e)}")
            return False
    
    def semantic_search(self, query: str, embedding_service, top_k: int = 10) -> List[Dict]:
        try:
            query_embedding = embedding_service.get_embedding(query)
            if query_embedding is None:
                logger.error("Sorgu embedding'i oluşturulamadı")
                return []
            
            search_body = {
                "knn": {
                    "field": "embedding",
                    "query_vector": query_embedding.tolist(),
                    "k": top_k,
                    "num_candidates": top_k * 2
                },
                "_source": ["chunk_id", "filename", "text", "chunk_index", "total_chunks"]
            }
            
            response = self.es.search(
                index=self.index_name,
                body=search_body
            )
            
            results = []
            for hit in response['hits']['hits']:
                result = {
                    'score': hit['_score'],
                    'chunk_id': hit['_source']['chunk_id'],
                    'filename': hit['_source']['filename'],
                    'text': hit['_source']['text'],
                    'chunk_index': hit['_source']['chunk_index'],
                    'total_chunks': hit['_source']['total_chunks']
                }
                results.append(result)
            
            logger.info(f"Arama tamamlandı: {len(results)} sonuç bulundu")
            return results
            
        except Exception as e:
            logger.error(f"Semantik arama hatası: {str(e)}")
            return []
    
    def hybrid_search(self, query: str, embedding_service, top_k: int = 10, 
                     text_weight: float = 0.3, vector_weight: float = 0.7) -> List[Dict]:
        try:
            query_embedding = embedding_service.get_embedding(query)
            if query_embedding is None:
                logger.error("Sorgu embedding'i oluşturulamadı")
                return []
            
            search_body = {
                "query": {
                    "bool": {
                        "should": [
                            {
                                "match": {
                                    "text": {
                                        "query": query,
                                        "boost": text_weight
                                    }
                                }
                            },
                            {
                                "knn": {
                                    "field": "embedding",
                                    "query_vector": query_embedding.tolist(),
                                    "k": top_k,
                                    "boost": vector_weight
                                }
                            }
                        ]
                    }
                },
                "size": top_k,
                "_source": ["chunk_id", "filename", "text", "chunk_index", "total_chunks"]
            }
            
            response = self.es.search(
                index=self.index_name,
                body=search_body
            )
            
            results = []
            for hit in response['hits']['hits']:
                result = {
                    'score': hit['_score'],
                    'chunk_id': hit['_source']['chunk_id'],
                    'filename': hit['_source']['filename'],
                    'text': hit['_source']['text'],
                    'chunk_index': hit['_source']['chunk_index'],
                    'total_chunks': hit['_source']['total_chunks']
                }
                results.append(result)
            
            logger.info(f"Hibrit arama tamamlandı: {len(results)} sonuç bulundu")
            return results
            
        except Exception as e:
            logger.error(f"Hibrit arama hatası: {str(e)}")
            return []
    
    def text_search(self, query: str, top_k: int = 10) -> List[Dict]:
        try:
            search_body = {
                "query": {
                    "multi_match": {
                        "query": query,
                        "fields": ["text"],
                        "type": "best_fields",
                        "fuzziness": "AUTO"
                    }
                },
                "size": top_k,
                "_source": ["chunk_id", "filename", "text", "chunk_index", "total_chunks"]
            }
            
            response = self.es.search(
                index=self.index_name,
                body=search_body
            )
            
            results = []
            for hit in response['hits']['hits']:
                result = {
                    'score': hit['_score'],
                    'chunk_id': hit['_source']['chunk_id'],
                    'filename': hit['_source']['filename'],
                    'text': hit['_source']['text'],
                    'chunk_index': hit['_source']['chunk_index'],
                    'total_chunks': hit['_source']['total_chunks']
                }
                results.append(result)
            
            logger.info(f"Metin araması tamamlandı: {len(results)} sonuç bulundu")
            return results
            
        except Exception as e:
            logger.error(f"Metin araması hatası: {str(e)}")
            return []
    
    def get_index_stats(self) -> Dict:
        try:
            stats = self.es.indices.stats(index=self.index_name)
            return {
                'total_docs': stats['indices'][self.index_name]['total']['docs']['count'],
                'index_size': stats['indices'][self.index_name]['total']['store']['size_in_bytes']
            }
        except Exception as e:
            logger.error(f"İstatistik alma hatası: {str(e)}")
            return {}
    
    def delete_index(self):
        try:
            if self.es.indices.exists(index=self.index_name):
                self.es.indices.delete(index=self.index_name)
                logger.info(f"Index silindi: {self.index_name}")
        except Exception as e:
            logger.error(f"Index silme hatası: {str(e)}")


if __name__ == "__main__":
    from embedding_service import EmbeddingService
    
    es_service = ElasticSearchService()
    embedding_service = EmbeddingService()
    
    test_docs = [
        {
            'chunk_id': 'test_1',
            'filename': 'test.txt',
            'text': 'Yapay zeka ve makine öğrenmesi',
            'embedding': embedding_service.get_embedding('Yapay zeka ve makine öğrenmesi').tolist()
        }
    ]
    
    success = es_service.index_documents(test_docs)
    print(f"Belge ekleme başarılı: {success}")
    
    results = es_service.semantic_search("AI nedir?", embedding_service)
    print(f"Arama sonuçları: {len(results)}")
