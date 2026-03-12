# # """
# # Beautiful Flask Web Interface for Bias Mitigation
# # NO GRADIO NEEDED!
# # """

# # from flask import Flask, render_template, request, jsonify
# # import torch
# # from models import BiasDetector
# # from models.bias_mitigator_v3 import EnhancedBiasMitigator
# # import os

# # app = Flask(__name__)

# # # Global models
# # detector = None
# # mitigator = None

# # def initialize_models():
# #     """Initialize models once at startup"""
# #     global detector, mitigator
    
# #     device = "cuda" if torch.cuda.is_available() else "cpu"
# #     print(f"🚀 Initializing models on {device}...")
    
# #     detector = BiasDetector(device=device)
# #     mitigator = EnhancedBiasMitigator(device=device)
    
# #     print("✅ Models ready!\n")

# # @app.route('/')
# # def index():
# #     """Serve the main page"""
# #     return render_template('index.html')

# # @app.route('/analyze', methods=['POST'])
# # def analyze():
# #     """Process text and return results"""
# #     try:
# #         data = request.json
# #         text = data.get('text', '').strip()
# #         max_length = int(data.get('max_length', 150))
# #         min_length = int(data.get('min_length', 50))
        
# #         if not text:
# #             return jsonify({'error': 'Please enter some text'}), 400
        
# #         # Check length
# #         word_count = len(text.split())
# #         if word_count > 800:
# #             return jsonify({'error': f'Text too long ({word_count} words). Maximum is 800 words.'}), 400
        
# #         print(f"\n📊 Processing {word_count} words...")
        
# #         # Detect bias
# #         bias_scores = detector.detect_all_biases(text)
        
# #         # Generate summary
# #         summary = mitigator.generate_unbiased_summary(
# #             text,
# #             bias_scores['overall'],
# #             max_length=max_length,
# #             min_length=min_length
# #         )
        
# #         # Prepare response
# #         result = {
# #             'summary': summary,
# #             'bias_scores': {
# #                 'gender': float(bias_scores['gender']),
# #                 'political': float(bias_scores['political']),
# #                 'cultural': float(bias_scores['cultural']),
# #                 'stereotype': float(bias_scores['stereotype']),
# #                 'overall': float(bias_scores['overall']),
# #                 'dominant': bias_scores['dominant_bias'].replace('_', ' ').title(),
# #                 'dominant_confidence': float(bias_scores['dominant_confidence']),
# #                 'label': detector.get_bias_label(bias_scores['overall'])
# #             },
# #             'stats': {
# #                 'input_words': word_count,
# #                 'input_chars': len(text),
# #                 'summary_words': len(summary.split()),
# #                 'summary_chars': len(summary),
# #                 'compression': round((1 - len(summary.split())/word_count) * 100, 1)
# #             }
# #         }
        
# #         print(f"✅ Analysis complete!\n")
        
# #         return jsonify(result)
    
# #     except Exception as e:
# #         print(f"❌ Error: {e}")
# #         import traceback
# #         traceback.print_exc()
# #         return jsonify({'error': str(e)}), 500

# # if __name__ == '__main__':
# #     print("="*70)
# #     print("🚀 STARTING FLASK WEB APP")
# #     print("="*70)
    
# #     # Initialize models
# #     initialize_models()
    
# #     print("\n" + "="*70)
# #     print("✅ WEB APP READY!")
# #     print("="*70)
# #     print("\n🌐 Open your browser and go to:")
# #     print("   http://localhost:5000")
# #     print("\n⌨️  Press Ctrl+C to stop the server\n")
    
# #     # Run Flask app
# #     app.run(debug=False, host='0.0.0.0', port=5000)



# from flask import Flask, render_template, request, jsonify
# import torch
# from inference.summarizer_inference import FairSummarizerInference
# from models.bias_detector import BiasDetector

# app = Flask(__name__)

# device = "cuda" if torch.cuda.is_available() else "cpu"

# summarizer = FairSummarizerInference(
#     model_path="./trained_fair_model",
#     device=device
# )

# detector = BiasDetector(device=device)


# @app.route("/")
# def index():
#     return render_template("index.html")


# @app.route("/analyze", methods=["POST"])
# def analyze():
#     try:
#         text = request.json.get("text", "")

#         bias_scores = detector.detect_all_biases(text)
#         summary = summarizer.summarize(text, bias_scores["overall"])

#         return jsonify({
#             "summary": summary,
#             "bias_scores": bias_scores,
#             "input_words": len(text.split()),
#             "summary_words": len(summary.split())
#         })

#     except Exception as e:
#         return jsonify({"error": str(e)}), 500


# if __name__ == "__main__":
#     app.run(host="0.0.0.0", port=5000)



"""
Flask App with File Upload Support (Video, Audio, PDF)
Extracts text from uploaded files for bias analysis
"""

from flask import Flask, render_template, request, jsonify, Response
import torch
from models import BiasDetector
from models.real_debiaser import RealDebiaser
import json
import time
import os
from werkzeug.utils import secure_filename
from pathlib import Path

# File extraction utilities
import PyPDF2
import pdfplumber
try:
    import whisper
    WHISPER_AVAILABLE = True
except:
    WHISPER_AVAILABLE = False
    print("⚠️  Whisper not available - using SpeechRecognition instead")

import speech_recognition as sr
from pydub import AudioSegment
from moviepy.editor import VideoFileClip

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {
    'pdf': ['.pdf'],
    'audio': ['.mp3', '.wav', '.m4a', '.ogg', '.flac'],
    'video': ['.mp4', '.avi', '.mov', '.mkv', '.webm']
}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Create upload folder
Path(UPLOAD_FOLDER).mkdir(exist_ok=True)

# Global models
detector = None
debiaser = None
whisper_model = None

def initialize_models():
    """Initialize models once at startup"""
    global detector, debiaser, whisper_model
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Initializing models on {device}...")
    
    detector = BiasDetector(device=device)
    debiaser = RealDebiaser(device=device)
    
    # Load Whisper for audio transcription (if available)
    if WHISPER_AVAILABLE:
        print("🎤 Loading Whisper model for audio transcription...")
        whisper_model = whisper.load_model("base")  # base model is ~150MB
        print("✅ Whisper ready!")
    
    print("✅ All models ready!\n")

def allowed_file(filename, file_type):
    """Check if file extension is allowed"""
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXTENSIONS.get(file_type, [])

def extract_text_from_pdf(file_path):
    """Extract text from PDF using multiple methods"""
    text = ""
    
    # Try pdfplumber first (better for complex PDFs)
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        
        if text.strip():
            return text.strip()
    except Exception as e:
        print(f"⚠️  pdfplumber failed: {e}")
    
    # Fallback to PyPDF2
    try:
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        print(f"⚠️  PyPDF2 failed: {e}")
    
    return text.strip() if text else None

def extract_audio_from_video(video_path, output_audio_path):
    """Extract audio track from video file"""
    try:
        video = VideoFileClip(video_path)
        video.audio.write_audiofile(output_audio_path, logger=None)
        video.close()
        return output_audio_path
    except Exception as e:
        print(f"❌ Video audio extraction failed: {e}")
        return None

def transcribe_audio_whisper(audio_path):
    """Transcribe audio using Whisper"""
    try:
        result = whisper_model.transcribe(audio_path)
        return result["text"]
    except Exception as e:
        print(f"❌ Whisper transcription failed: {e}")
        return None

def transcribe_audio_sr(audio_path):
    """Transcribe audio using SpeechRecognition (fallback)"""
    try:
        # Convert to WAV if needed
        audio = AudioSegment.from_file(audio_path)
        wav_path = audio_path.rsplit('.', 1)[0] + '_temp.wav'
        audio.export(wav_path, format='wav')
        
        # Transcribe
        recognizer = sr.Recognizer()
        with sr.AudioFile(wav_path) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)
        
        # Cleanup
        if os.path.exists(wav_path):
            os.remove(wav_path)
        
        return text
    except Exception as e:
        print(f"❌ SpeechRecognition failed: {e}")
        return None

def process_uploaded_file(file, file_type):
    """Process uploaded file and extract text"""
    try:
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        extracted_text = None
        
        if file_type == 'pdf':
            print(f"📄 Extracting text from PDF: {filename}")
            extracted_text = extract_text_from_pdf(file_path)
        
        elif file_type == 'audio':
            print(f"🎤 Transcribing audio: {filename}")
            if WHISPER_AVAILABLE and whisper_model:
                extracted_text = transcribe_audio_whisper(file_path)
            else:
                extracted_text = transcribe_audio_sr(file_path)
        
        elif file_type == 'video':
            print(f"🎬 Processing video: {filename}")
            # Extract audio from video
            audio_path = file_path.rsplit('.', 1)[0] + '_audio.wav'
            audio_path = extract_audio_from_video(file_path, audio_path)
            
            if audio_path:
                if WHISPER_AVAILABLE and whisper_model:
                    extracted_text = transcribe_audio_whisper(audio_path)
                else:
                    extracted_text = transcribe_audio_sr(audio_path)
                
                # Cleanup audio file
                if os.path.exists(audio_path):
                    os.remove(audio_path)
        
        # Cleanup uploaded file
        if os.path.exists(file_path):
            os.remove(file_path)
        
        return extracted_text
    
    except Exception as e:
        print(f"❌ File processing error: {e}")
        return None

@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index_upload.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and text extraction"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        file_type = request.form.get('file_type')
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not file_type or file_type not in ['pdf', 'audio', 'video']:
            return jsonify({'error': 'Invalid file type'}), 400
        
        if not allowed_file(file.filename, file_type):
            return jsonify({
                'error': f'Invalid file format. Allowed: {", ".join(ALLOWED_EXTENSIONS[file_type])}'
            }), 400
        
        # Process file and extract text
        extracted_text = process_uploaded_file(file, file_type)
        
        if not extracted_text:
            return jsonify({'error': 'Could not extract text from file'}), 400
        
        # Check word count
        word_count = len(extracted_text.split())
        if word_count > 800:
            # Truncate to 800 words
            words = extracted_text.split()[:800]
            extracted_text = ' '.join(words)
            word_count = 800
        
        return jsonify({
            'success': True,
            'text': extracted_text,
            'word_count': word_count,
            'message': f'Successfully extracted {word_count} words from {file_type}'
        })
    
    except Exception as e:
        print(f"❌ Upload error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/analyze', methods=['POST'])
def analyze():
    """Analyze text and return bias scores"""
    try:
        data = request.json
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({'error': 'Please enter some text'}), 400
        
        word_count = len(text.split())
        if word_count > 800:
            return jsonify({'error': f'Text too long ({word_count} words). Maximum is 800 words.'}), 400
        
        print(f"\n📊 Analyzing text ({word_count} words)...")
        
        bias_scores = detector.detect_all_biases(text)
        
        result = {
            'bias_scores': {
                'gender': float(bias_scores['gender']),
                'political': float(bias_scores['political']),
                'cultural': float(bias_scores['cultural']),
                'stereotype': float(bias_scores['stereotype']),
                'overall': float(bias_scores['overall']),
                'dominant': bias_scores['dominant_bias'].replace('_', ' ').title(),
                'dominant_confidence': float(bias_scores['dominant_confidence']),
                'label': detector.get_bias_label(bias_scores['overall'])
            },
            'word_count': word_count
        }
        
        print(f"✅ Analysis complete! Overall bias: {bias_scores['overall']:.1%}\n")
        
        return jsonify(result)
    
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/generate_summary', methods=['POST'])
def generate_summary():
    """Generate unbiased summary with streaming"""
    data = request.json
    text = data.get('text', '').strip()
    max_length = int(data.get('max_length', 150))
    min_length = int(data.get('min_length', 60))
    bias_score = float(data.get('bias_score', 0.5))
    
    def generate():
        try:
            print(f"\n🛡️ Generating unbiased summary (bias: {bias_score:.1%})...")
            
            summary = debiaser.generate_unbiased_summary(
                text,
                bias_score,
                max_length=max_length,
                min_length=min_length
            )
            
            print(f"✅ Generated ({len(summary.split())} words)")
            
            words = summary.split()
            for i, word in enumerate(words):
                chunk = {
                    'word': word,
                    'is_last': i == len(words) - 1,
                    'total_words': len(words)
                }
                yield f"data: {json.dumps(chunk)}\n\n"
                time.sleep(0.05)
        
        except Exception as e:
            print(f"❌ Generation error: {e}")
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
    
    return Response(generate(), mimetype='text/event-stream')

if __name__ == '__main__':
    print("="*70)
    print("🚀 STARTING BIAS MITIGATION APP WITH FILE UPLOAD")
    print("="*70)
    
    initialize_models()
    
    print("\n" + "="*70)
    print("✅ WEB APP READY!")
    print("="*70)
    print("\n🌐 Open: http://localhost:5000")
    print("📁 Supports: PDF, Audio (MP3/WAV), Video (MP4/AVI)")
    print("⌨️  Press Ctrl+C to stop\n")
    
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)