from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import os

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

ALLOWED_EXTENSIONS = {'pdf', 'docx', 'txt'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>PDF Upload Test</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
    </head>
    <body>
        <div class="container mt-5">
            <h1>PDF Upload Test</h1>
            <div class="row">
                <div class="col-md-8">
                    <input type="file" class="form-control" id="fileUpload" accept=".pdf,.docx,.txt" multiple>
                </div>
                <div class="col-md-4">
                    <button class="btn btn-primary w-100" onclick="uploadFiles()">Yükle</button>
                </div>
            </div>
            <div id="result" class="mt-3"></div>
        </div>
        
        <script>
        function uploadFiles() {
            const fileInput = document.getElementById('fileUpload');
            const files = fileInput.files;
            
            if (files.length === 0) {
                document.getElementById('result').innerHTML = '<div class="alert alert-warning">Dosya seçin!</div>';
                return;
            }
            
            const formData = new FormData();
            for (let i = 0; i < files.length; i++) {
                formData.append('files', files[i]);
            }
            
            fetch('/upload', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    document.getElementById('result').innerHTML = '<div class="alert alert-success">' + data.message + '</div>';
                } else {
                    document.getElementById('result').innerHTML = '<div class="alert alert-danger">' + data.message + '</div>';
                }
            })
            .catch(error => {
                document.getElementById('result').innerHTML = '<div class="alert alert-danger">Hata: ' + error.message + '</div>';
            });
        }
        </script>
    </body>
    </html>
    '''

@app.route('/upload', methods=['POST'])
def upload_files():
    try:
        if 'files' not in request.files:
            return jsonify({'success': False, 'message': 'Dosya bulunamadı'})
        
        files = request.files.getlist('files')
        uploaded_count = 0
        
        # documents klasörünü oluştur
        os.makedirs('documents', exist_ok=True)
        
        for file in files:
            if file and file.filename and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                file_path = os.path.join('documents', filename)
                file.save(file_path)
                uploaded_count += 1
        
        if uploaded_count > 0:
            return jsonify({'success': True, 'message': f'{uploaded_count} dosya yüklendi'})
        else:
            return jsonify({'success': False, 'message': 'Geçerli dosya bulunamadı'})
            
    except Exception as e:
        return jsonify({'success': False, 'message': f'Hata: {str(e)}'})

if __name__ == '__main__':
    app.run(debug=True, port=5001)
