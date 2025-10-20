import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Optional
import logging
import pickle
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbeddingService:
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self.embedding_dim = 384
        
        self._load_model()
    
    def _load_model(self):
        try:
            logger.info(f"Model yükleniyor: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            logger.info("Model başarıyla yüklendi")
        except Exception as e:
            logger.error(f"Model yükleme hatası: {str(e)}")
            raise
    
    def get_embedding(self, text: str) -> Optional[np.ndarray]:
        if not text or not text.strip():
            return None
        
        try:
            text = text.strip()
            if len(text) > 512:
                text = text[:512]
            
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding
            
        except Exception as e:
            logger.error(f"Embedding oluşturma hatası: {str(e)}")
            return None
    
    def get_embeddings_batch(self, texts: List[str], batch_size: int = 32) -> List[Optional[np.ndarray]]:
        if not texts:
            return []
        
        embeddings = []
        
        try:
            cleaned_texts = []
            for text in texts:
                if text and text.strip():
                    text = text.strip()
                    if len(text) > 512:
                        text = text[:512]
                    cleaned_texts.append(text)
                else:
                    cleaned_texts.append("")
            
            for i in range(0, len(cleaned_texts), batch_size):
                batch_texts = cleaned_texts[i:i + batch_size]
                
                valid_texts = [text for text in batch_texts if text]
                valid_indices = [i for i, text in enumerate(batch_texts) if text]
                
                if valid_texts:
                    batch_embeddings = self.model.encode(valid_texts, convert_to_numpy=True)
                    
                    batch_result = [None] * len(batch_texts)
                    for j, idx in enumerate(valid_indices):
                        batch_result[idx] = batch_embeddings[j]
                    
                    embeddings.extend(batch_result)
                else:
                    embeddings.extend([None] * len(batch_texts))
            
            logger.info(f"{len(texts)} metin için embedding oluşturuldu")
            return embeddings
            
        except Exception as e:
            logger.error(f"Batch embedding oluşturma hatası: {str(e)}")
            return [None] * len(texts)
    
    def process_documents(self, documents: List[Dict]) -> List[Dict]:
        if not documents:
            return []
        
        logger.info(f"{len(documents)} belge için embedding oluşturuluyor...")
        
        texts = [doc.get('text', '') for doc in documents]
        
        embeddings = self.get_embeddings_batch(texts)
        
        processed_docs = []
        for i, doc in enumerate(documents):
            if embeddings[i] is not None:
                processed_doc = doc.copy()
                processed_doc['embedding'] = embeddings[i].tolist()
                processed_doc['embedding_dim'] = len(embeddings[i])
                processed_docs.append(processed_doc)
            else:
                logger.warning(f"Embedding oluşturulamadı: {doc.get('chunk_id', 'unknown')}")
        
        logger.info(f"{len(processed_docs)} belge başarıyla işlendi")
        return processed_docs
    
    def save_embeddings(self, documents: List[Dict], file_path: str):
        try:
            with open(file_path, 'wb') as f:
                pickle.dump(documents, f)
            logger.info(f"Embedding'ler kaydedildi: {file_path}")
        except Exception as e:
            logger.error(f"Embedding kaydetme hatası: {str(e)}")
    
    def load_embeddings(self, file_path: str) -> List[Dict]:
        try:
            if os.path.exists(file_path):
                with open(file_path, 'rb') as f:
                    documents = pickle.load(f)
                logger.info(f"Embedding'ler yüklendi: {file_path}")
                return documents
            else:
                logger.warning(f"Dosya bulunamadı: {file_path}")
                return []
        except Exception as e:
            logger.error(f"Embedding yükleme hatası: {str(e)}")
            return []
    
    def calculate_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        try:
            dot_product = np.dot(embedding1, embedding2)
            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Similarity hesaplama hatası: {str(e)}")
            return 0.0


if __name__ == "__main__":
    service = EmbeddingService()
    
    test_texts = [
        "Yapay zeka nedir?",
        "Makine öğrenmesi algoritmaları",
        "Derin öğrenme ve sinir ağları"
    ]
    
    embeddings = service.get_embeddings_batch(test_texts)
    print(f"Oluşturulan embedding sayısı: {len(embeddings)}")
    
    if len(embeddings) >= 2:
        similarity = service.calculate_similarity(embeddings[0], embeddings[1])
        print(f"İlk iki metin arasındaki benzerlik: {similarity:.4f}")
