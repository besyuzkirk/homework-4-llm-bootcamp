from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from typing import List, Dict, Optional
import logging
import uuid

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QdrantService:
    
    def __init__(self, host: str = "localhost", port: int = 6333, collection_name: str = "semantic_search"):
        self.host = host
        self.port = port
        self.collection_name = collection_name
        
        self.client = QdrantClient(host=host, port=port)
        
        self._test_connection()
        
        self._create_collection()
    
    def _test_connection(self):
        try:
            collections = self.client.get_collections()
            logger.info(f"Qdrant bağlantısı başarılı: {len(collections.collections)} collection bulundu")
        except Exception as e:
            logger.error(f"Qdrant bağlantı hatası: {str(e)}")
            raise
    
    def _create_collection(self):
        try:
            collections = self.client.get_collections()
            collection_names = [col.name for col in collections.collections]
            
            if self.collection_name in collection_names:
                logger.info(f"Collection zaten mevcut: {self.collection_name}")
            else:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=384,
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"Collection oluşturuldu: {self.collection_name}")
                
        except Exception as e:
            logger.error(f"Collection oluşturma hatası: {str(e)}")
            raise
    
    def upsert_documents(self, documents: List[Dict]) -> bool:
        if not documents:
            logger.warning("Eklenecek belge bulunamadı")
            return False
        
        try:
            points = []
            for doc in documents:
                point = PointStruct(
                    id=str(uuid.uuid4()),
                    vector=doc.get('embedding', []),
                    payload={
                        'chunk_id': doc.get('chunk_id'),
                        'filename': doc.get('filename'),
                        'file_path': doc.get('file_path'),
                        'text': doc.get('text'),
                        'chunk_index': doc.get('chunk_index'),
                        'total_chunks': doc.get('total_chunks')
                    }
                )
                points.append(point)
            
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            
            logger.info(f"Başarıyla eklenen belge sayısı: {len(points)}")
            return True
            
        except Exception as e:
            logger.error(f"Belge ekleme hatası: {str(e)}")
            return False
    
    def semantic_search(self, query_embedding: List[float], top_k: int = 10) -> List[Dict]:
        try:
            search_result = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=top_k,
                with_payload=True
            )
            
            results = []
            for hit in search_result:
                result = {
                    'score': hit.score,
                    'chunk_id': hit.payload.get('chunk_id'),
                    'filename': hit.payload.get('filename'),
                    'text': hit.payload.get('text'),
                    'chunk_index': hit.payload.get('chunk_index'),
                    'total_chunks': hit.payload.get('total_chunks')
                }
                results.append(result)
            
            logger.info(f"Arama tamamlandı: {len(results)} sonuç bulundu")
            return results
            
        except Exception as e:
            logger.error(f"Semantik arama hatası: {str(e)}")
            return []
    
    def search_with_filter(self, query_embedding: List[float], filter_conditions: Dict, 
                          top_k: int = 10) -> List[Dict]:
        try:
            filter_condition = models.Filter(
                must=[
                    models.FieldCondition(
                        key=key,
                        match=models.MatchValue(value=value)
                    )
                    for key, value in filter_conditions.items()
                ]
            )
            
            search_result = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                query_filter=filter_condition,
                limit=top_k,
                with_payload=True
            )
            
            results = []
            for hit in search_result:
                result = {
                    'score': hit.score,
                    'chunk_id': hit.payload.get('chunk_id'),
                    'filename': hit.payload.get('filename'),
                    'text': hit.payload.get('text'),
                    'chunk_index': hit.payload.get('chunk_index'),
                    'total_chunks': hit.payload.get('total_chunks')
                }
                results.append(result)
            
            logger.info(f"Filtreli arama tamamlandı: {len(results)} sonuç bulundu")
            return results
            
        except Exception as e:
            logger.error(f"Filtreli arama hatası: {str(e)}")
            return []
    
    def get_collection_info(self) -> Dict:
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                'points_count': info.points_count,
                'vectors_count': info.vectors_count,
                'status': info.status
            }
        except Exception as e:
            logger.error(f"Collection bilgi alma hatası: {str(e)}")
            return {}
    
    def delete_collection(self):
        try:
            self.client.delete_collection(self.collection_name)
            logger.info(f"Collection silindi: {self.collection_name}")
        except Exception as e:
            logger.error(f"Collection silme hatası: {str(e)}")
    
    def clear_collection(self):
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(
                    points=[str(i) for i in range(1000000)]
                )
            )
            logger.info(f"Collection temizlendi: {self.collection_name}")
        except Exception as e:
            logger.error(f"Collection temizleme hatası: {str(e)}")


if __name__ == "__main__":
    from embedding_service import EmbeddingService
    
    qdrant_service = QdrantService()
    embedding_service = EmbeddingService()
    
    test_docs = [
        {
            'chunk_id': 'test_1',
            'filename': 'test.txt',
            'text': 'Yapay zeka ve makine öğrenmesi',
            'embedding': embedding_service.get_embedding('Yapay zeka ve makine öğrenmesi').tolist()
        }
    ]
    
    success = qdrant_service.upsert_documents(test_docs)
    print(f"Belge ekleme başarılı: {success}")
    
    query_embedding = embedding_service.get_embedding("AI nedir?").tolist()
    results = qdrant_service.semantic_search(query_embedding)
    print(f"Arama sonuçları: {len(results)}")
