#!/bin/bash

echo "🚀 Semantik Arama Motoru Başlatılıyor..."

# Docker Compose ile servisleri başlat
echo "📦 Docker servisleri başlatılıyor..."
docker-compose up -d

# Servislerin hazır olmasını bekle
echo "⏳ Servislerin hazır olması bekleniyor..."
sleep 10

# ElasticSearch bağlantısını test et
echo "🔍 ElasticSearch bağlantısı test ediliyor..."
until curl -s http://localhost:9200 > /dev/null; do
    echo "ElasticSearch henüz hazır değil, bekleniyor..."
    sleep 5
done
echo "✅ ElasticSearch hazır!"

# Qdrant bağlantısını test et
echo "🔍 Qdrant bağlantısı test ediliyor..."
until curl -s http://localhost:6333/collections > /dev/null; do
    echo "Qdrant henüz hazır değil, bekleniyor..."
    sleep 5
done
echo "✅ Qdrant hazır!"

# Python uygulamasını başlat
echo "🐍 Python uygulaması başlatılıyor..."
python3 main.py
