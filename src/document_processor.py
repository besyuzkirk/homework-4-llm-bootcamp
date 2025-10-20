import os
import re
import PyPDF2
from docx import Document
from typing import List, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentProcessor:
    
    def __init__(self):
        self.supported_formats = ['.pdf', '.docx', '.txt']
    
    def read_document(self, file_path: str) -> Optional[str]:
        try:
            file_ext = os.path.splitext(file_path)[1].lower()
            
            if file_ext == '.pdf':
                return self._read_pdf(file_path)
            elif file_ext == '.docx':
                return self._read_docx(file_path)
            elif file_ext == '.txt':
                return self._read_txt(file_path)
            else:
                logger.warning(f"Desteklenmeyen dosya formatı: {file_ext}")
                return None
                
        except Exception as e:
            logger.error(f"Belge okuma hatası {file_path}: {str(e)}")
            return None
    
    def _read_pdf(self, file_path: str) -> str:
        """PDF dosyasını okur"""
        text = ""
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        return text
    
    def _read_docx(self, file_path: str) -> str:
        """Word dosyasını okur"""
        doc = Document(file_path)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text
    
    def _read_txt(self, file_path: str) -> str:
        """Metin dosyasını okur"""
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()
    
    def clean_text(self, text: str) -> str:
        """
        Metni temizler ve normalize eder
        
        Args:
            text: Ham metin
            
        Returns:
            Temizlenmiş metin
        """
        if not text:
            return ""
        
        # Gereksiz boşlukları temizle
        text = re.sub(r'\s+', ' ', text)
        
        # Özel karakterleri temizle
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)]', '', text)
        
        # Çoklu noktalama işaretlerini tekile indir
        text = re.sub(r'\.{2,}', '.', text)
        text = re.sub(r'\,{2,}', ',', text)
        
        # Başlangıç ve bitişteki boşlukları temizle
        text = text.strip()
        
        return text
    
    def split_into_chunks(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """
        Metni parçalara böler
        
        Args:
            text: Bölünecek metin
            chunk_size: Her parçanın maksimum boyutu
            overlap: Parçalar arasındaki örtüşme
            
        Returns:
            Metin parçalarının listesi
        """
        if not text:
            return []
        
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk = ' '.join(words[i:i + chunk_size])
            if chunk.strip():
                chunks.append(chunk.strip())
        
        return chunks
    
    def process_documents(self, documents_dir: str) -> List[Dict]:
        """
        Belirli bir dizindeki tüm belgeleri işler
        
        Args:
            documents_dir: Belgelerin bulunduğu dizin
            
        Returns:
            İşlenmiş belge bilgilerinin listesi
        """
        processed_docs = []
        
        if not os.path.exists(documents_dir):
            logger.error(f"Dizin bulunamadı: {documents_dir}")
            return processed_docs
        
        for filename in os.listdir(documents_dir):
            file_path = os.path.join(documents_dir, filename)
            
            if os.path.isfile(file_path):
                file_ext = os.path.splitext(filename)[1].lower()
                
                if file_ext in self.supported_formats:
                    logger.info(f"İşleniyor: {filename}")
                    
                    # Belgeyi oku
                    raw_text = self.read_document(file_path)
                    
                    if raw_text:
                        # Metni temizle
                        clean_text = self.clean_text(raw_text)
                        
                        # Parçalara böl
                        chunks = self.split_into_chunks(clean_text)
                        
                        # Her parça için bilgi oluştur
                        for i, chunk in enumerate(chunks):
                            doc_info = {
                                'filename': filename,
                                'file_path': file_path,
                                'chunk_id': f"{filename}_{i}",
                                'text': chunk,
                                'chunk_index': i,
                                'total_chunks': len(chunks)
                            }
                            processed_docs.append(doc_info)
                    
                    logger.info(f"Tamamlandı: {filename} ({len(chunks)} parça)")
        
        logger.info(f"Toplam {len(processed_docs)} belge parçası işlendi")
        return processed_docs


if __name__ == "__main__":
    # Test
    processor = DocumentProcessor()
    docs = processor.process_documents("documents")
    print(f"İşlenen belge sayısı: {len(docs)}")
