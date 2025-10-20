import os
import sys
import logging
from flask import Flask, render_template, request, jsonify
from typing import List, Dict, Optional
import json
from werkzeug.utils import secure_filename

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from document_processor import DocumentProcessor
from embedding_service import EmbeddingService
from elasticsearch_service import ElasticSearchService
from qdrant_service import QdrantService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

document_processor = DocumentProcessor()
embedding_service = EmbeddingService()
elasticsearch_service = ElasticSearchService()
qdrant_service = QdrantService()

ALLOWED_EXTENSIONS = {'pdf', 'docx', 'txt'}


def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


class SemanticSearchEngine:
    
    def __init__(self):
        self.documents_dir = "documents"
        self.embeddings_cache_file = "embeddings_cache.pkl"
        
    def process_documents(self) -> bool:
        try:
            logger.info("Belge işleme başlatılıyor...")
            
            documents = document_processor.process_documents(self.documents_dir)
            if not documents:
                logger.warning("İşlenecek belge bulunamadı")
                return False
            
            documents_with_embeddings = embedding_service.process_documents(documents)
            if not documents_with_embeddings:
                logger.error("Embedding oluşturulamadı")
                return False
            
            es_success = elasticsearch_service.index_documents(documents_with_embeddings)
            logger.info(f"ElasticSearch ekleme: {'Başarılı' if es_success else 'Başarısız'}")
            
            qdrant_success = qdrant_service.upsert_documents(documents_with_embeddings)
            logger.info(f"Qdrant ekleme: {'Başarılı' if qdrant_success else 'Başarısız'}")
            
            embedding_service.save_embeddings(documents_with_embeddings, self.embeddings_cache_file)
            
            logger.info(f"Toplam {len(documents_with_embeddings)} belge işlendi")
            return es_success or qdrant_success
            
        except Exception as e:
            logger.error(f"Belge işleme hatası: {str(e)}")
            return False
    
    def search(self, query: str, search_type: str = "semantic", top_k: int = 10) -> List[Dict]:
        try:
            if search_type == "semantic":
                results = elasticsearch_service.semantic_search(query, embedding_service, top_k)
            elif search_type == "hybrid":
                results = elasticsearch_service.hybrid_search(query, embedding_service, top_k)
            elif search_type == "text":
                results = elasticsearch_service.text_search(query, top_k)
            elif search_type == "qdrant":
                query_embedding = embedding_service.get_embedding(query)
                if query_embedding is not None:
                    results = qdrant_service.semantic_search(query_embedding.tolist(), top_k)
                else:
                    logger.error("Qdrant için embedding oluşturulamadı")
                    return []
            else:
                logger.error(f"Bilinmeyen arama türü: {search_type}")
                return []
            
            return results
            
        except Exception as e:
            logger.error(f"Arama hatası: {str(e)}")
            return []
    
    def get_stats(self) -> Dict:
        try:
            es_stats = elasticsearch_service.get_index_stats()
            qdrant_stats = qdrant_service.get_collection_info()
            
            return {
                'elasticsearch': es_stats,
                'qdrant': qdrant_stats,
                'total_documents': es_stats.get('total_docs', 0)
            }
        except Exception as e:
            logger.error(f"İstatistik alma hatası: {str(e)}")
            return {}


search_engine = SemanticSearchEngine()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/process_documents', methods=['POST'])
def api_process_documents():
    try:
        success = search_engine.process_documents()
        return jsonify({
            'success': success,
            'message': 'Belgeler başarıyla işlendi' if success else 'Belge işleme başarısız'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Hata: {str(e)}'
        }), 500


@app.route('/api/search', methods=['POST'])
def api_search():
    try:
        data = request.get_json()
        query = data.get('query', '')
        search_type = data.get('search_type', 'semantic')
        top_k = data.get('top_k', 10)
        
        if not query.strip():
            return jsonify({
                'success': False,
                'message': 'Arama sorgusu boş olamaz'
            }), 400
        
        results = search_engine.search(query, search_type, top_k)
        
        return jsonify({
            'success': True,
            'results': results,
            'query': query,
            'search_type': search_type,
            'total_results': len(results)
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Arama hatası: {str(e)}'
        }), 500


@app.route('/api/stats', methods=['GET'])
def api_stats():
    try:
        stats = search_engine.get_stats()
        return jsonify({
            'success': True,
            'stats': stats
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'İstatistik alma hatası: {str(e)}'
        }), 500


@app.route('/api/upload_files', methods=['POST'])
def api_upload_files():
    try:
        if 'files' not in request.files:
            return jsonify({
                'success': False,
                'message': 'Dosya bulunamadı'
            }), 400
        
        files = request.files.getlist('files')
        uploaded_count = 0
        
        for file in files:
            if file and file.filename and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                
                file_path = os.path.join('documents', filename)
                file.save(file_path)
                
                logger.info(f"Dosya yüklendi: {filename}")
                uploaded_count += 1
            else:
                logger.warning(f"Geçersiz dosya: {file.filename if file else 'None'}")
        
        if uploaded_count > 0:
            try:
                logger.info(f"{uploaded_count} dosya yüklendi, işleme başlanıyor...")
                process_success = search_engine.process_documents()
                
                if process_success:
                    return jsonify({
                        'success': True,
                        'message': f'{uploaded_count} dosya yüklendi ve işlendi',
                        'uploaded_count': uploaded_count,
                        'processed': True
                    })
                else:
                    return jsonify({
                        'success': True,
                        'message': f'{uploaded_count} dosya yüklendi ama işleme başarısız',
                        'uploaded_count': uploaded_count,
                        'processed': False
                    })
            except Exception as e:
                logger.error(f"Dosya işleme hatası: {str(e)}")
                return jsonify({
                    'success': True,
                    'message': f'{uploaded_count} dosya yüklendi ama işleme hatası: {str(e)}',
                    'uploaded_count': uploaded_count,
                    'processed': False
                })
        else:
            return jsonify({
                'success': False,
                'message': 'Geçerli dosya bulunamadı'
            }), 400
            
    except Exception as e:
        logger.error(f"Dosya yükleme hatası: {str(e)}")
        return jsonify({
            'success': False,
            'message': f'Dosya yükleme hatası: {str(e)}'
        }), 500


if __name__ == "__main__":
    logger.info("Semantik Arama Motoru başlatılıyor...")
    
    success = search_engine.process_documents()
    if success:
        logger.info("Belgeler başarıyla işlendi")
    else:
        logger.warning("Belge işleme başarısız veya belge bulunamadı")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
