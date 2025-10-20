# Semantik Arama Motoru

Bu proje, belgeler üzerinde semantik arama yapabilen bir sistemdir.

## Kurulum

1. Gerekli paketleri yükleyin:
```bash
pip install -r requirements.txt
```

2. ElasticSearch'i başlatın (Docker ile):
```bash
docker run -d --name elasticsearch -p 9200:9200 -e "discovery.type=single-node" elasticsearch:8.11.0
```

3. Qdrant'ı başlatın (Docker ile, opsiyonel):
```bash
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
```

## Kullanım

1. Belgeleri `documents/` klasörüne koyun
2. Ana uygulamayı çalıştırın:
```bash
python main.py
```

## Özellikler

- PDF ve Word belgelerini okuma
- Metin temizleme ve ön işleme
- Sentence-transformers ile embedding oluşturma
- ElasticSearch ile semantik arama
- Qdrant ile alternatif arama (opsiyonel)
- Web arayüzü ile arama
