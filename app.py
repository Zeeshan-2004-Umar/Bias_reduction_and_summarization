"""
Flask App with File Upload Support (Video, Audio, PDF)
Fixed file locking issues for Windows compatibility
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
import gc

# File extraction utilities
import PyPDF2
try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except:
    PDFPLUMBER_AVAILABLE = False

try:
    import whisper
    WHISPER_AVAILABLE = True
except:
    WHISPER_AVAILABLE = False
    print("⚠️  Whisper not available - using SpeechRecognition instead")

try:
    import speech_recognition as sr
    SR_AVAILABLE = True
except:
    SR_AVAILABLE = False
    print("⚠️  SpeechRecognition not available")

try:
    from pydub import AudioSegment
    PYDUB_AVAILABLE = True
except:
    PYDUB_AVAILABLE = False
    print("⚠️  pydub not available")

try:
    from moviepy.editor import VideoFileClip
    MOVIEPY_AVAILABLE = True
except:
    MOVIEPY_AVAILABLE = False
    print("⚠️  moviepy not available")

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
        try:
            print("🎤 Loading Whisper model for audio transcription...")
            whisper_model = whisper.load_model("base")
            print("✅ Whisper ready!")
        except Exception as e:
            print(f"⚠️  Could not load Whisper: {e}")
            whisper_model = None
    
    print("✅ All models ready!\n")

def allowed_file(filename, file_type):
    """Check if file extension is allowed"""
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXTENSIONS.get(file_type, [])

def safe_remove(filepath, max_attempts=5):
    """Safely remove a file with retry logic for Windows"""
    for attempt in range(max_attempts):
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
                return True
        except PermissionError:
            # File is still locked, wait and retry
            time.sleep(0.2 * (attempt + 1))
            gc.collect()  # Force garbage collection
        except Exception as e:
            print(f"⚠️  Error removing {filepath}: {e}")
            break
    return False

def extract_text_from_pdf(file_path):
    """Extract text from PDF using multiple methods"""
    text = ""
    
    # Try pdfplumber first (better for complex PDFs)
    if PDFPLUMBER_AVAILABLE:
        try:
            import pdfplumber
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
        raise Exception(f"PDF text extraction failed: {str(e)}")
    
    if not text.strip():
        raise Exception("PDF appears to be empty or contains only images (OCR not supported)")
    
    return text.strip()

def extract_audio_from_video(video_path, output_audio_path):
    """Extract audio track from video file"""
    if not MOVIEPY_AVAILABLE:
        raise Exception("Video processing not available - install moviepy: pip install moviepy")
    
    video = None
    try:
        print(f"  📹 Extracting audio from video...")
        video = VideoFileClip(video_path)
        
        if video.audio is None:
            raise Exception("Video file has no audio track")
        
        video.audio.write_audiofile(output_audio_path, logger=None, verbose=False)
        print(f"  ✅ Audio extracted to WAV")
        return output_audio_path
    except Exception as e:
        print(f"  ❌ Video audio extraction failed: {e}")
        raise Exception(f"Could not extract audio from video: {str(e)}")
    finally:
        # Properly close video to release file handles
        if video:
            try:
                if video.audio:
                    video.audio.close()
                video.close()
            except:
                pass
        gc.collect()  # Force garbage collection

def transcribe_audio_whisper(audio_path):
    """Transcribe audio using Whisper"""
    if not WHISPER_AVAILABLE or whisper_model is None:
        raise Exception("Whisper not available")
    
    try:
        print(f"  🎤 Transcribing with Whisper...")
        result = whisper_model.transcribe(audio_path, fp16=False)
        text = result["text"].strip()
        print(f"  ✅ Transcribed: {len(text)} characters")
        return text
    except Exception as e:
        print(f"  ❌ Whisper transcription failed: {e}")
        raise Exception(f"Whisper transcription failed: {str(e)}")

def transcribe_audio_sr(audio_path):
    """Transcribe audio using SpeechRecognition (fallback)"""
    if not SR_AVAILABLE:
        raise Exception("SpeechRecognition not available - install: pip install SpeechRecognition")
    
    if not PYDUB_AVAILABLE:
        raise Exception("pydub not available - install: pip install pydub")
    
    audio = None
    wav_path = None
    
    try:
        print(f"  🎤 Transcribing with Google Speech Recognition...")
        
        # Convert to WAV if needed
        file_ext = os.path.splitext(audio_path)[1].lower()
        if file_ext != '.wav':
            print(f"  🔄 Converting {file_ext} to WAV...")
            audio = AudioSegment.from_file(audio_path)
            wav_path = audio_path.rsplit('.', 1)[0] + '_temp.wav'
            audio.export(wav_path, format='wav')
            # Close the audio segment
            audio = None
            gc.collect()
        else:
            wav_path = audio_path
        
        # Transcribe
        recognizer = sr.Recognizer()
        with sr.AudioFile(wav_path) as source:
            # Adjust for ambient noise
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)
        
        # Cleanup temp file
        if wav_path != audio_path:
            safe_remove(wav_path)
        
        print(f"  ✅ Transcribed: {len(text)} characters")
        return text.strip()
    except sr.UnknownValueError:
        raise Exception("Could not understand audio - speech may be unclear or inaudible")
    except sr.RequestError as e:
        raise Exception(f"Speech recognition service error: {str(e)}")
    except Exception as e:
        print(f"  ❌ SpeechRecognition failed: {e}")
        raise Exception(f"Audio transcription failed: {str(e)}")
    finally:
        # Cleanup temp file with retry
        if wav_path and wav_path != audio_path:
            safe_remove(wav_path)
        gc.collect()

def process_uploaded_file(file, file_type):
    """Process uploaded file and extract text"""
    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    audio_path = None
    
    try:
        file.save(file_path)
        print(f"\n📁 Processing {file_type}: {filename}")
        
        extracted_text = None
        
        if file_type == 'pdf':
            print(f"📄 Extracting text from PDF...")
            extracted_text = extract_text_from_pdf(file_path)
        
        elif file_type == 'audio':
            print(f"🎤 Processing audio file...")
            
            # Try Whisper first (more accurate)
            if WHISPER_AVAILABLE and whisper_model:
                try:
                    extracted_text = transcribe_audio_whisper(file_path)
                except Exception as e:
                    print(f"  ⚠️  Whisper failed, trying SpeechRecognition: {e}")
                    if SR_AVAILABLE:
                        extracted_text = transcribe_audio_sr(file_path)
                    else:
                        raise e
            # Fallback to SpeechRecognition
            elif SR_AVAILABLE:
                extracted_text = transcribe_audio_sr(file_path)
            else:
                raise Exception("No audio transcription libraries available. Install either: pip install openai-whisper OR pip install SpeechRecognition")
        
        elif file_type == 'video':
            print(f"🎬 Processing video file...")
            
            # Extract audio from video
            audio_path = file_path.rsplit('.', 1)[0] + '_audio.wav'
            audio_path = extract_audio_from_video(file_path, audio_path)
            
            # Transcribe the extracted audio
            if WHISPER_AVAILABLE and whisper_model:
                try:
                    extracted_text = transcribe_audio_whisper(audio_path)
                except Exception as e:
                    print(f"  ⚠️  Whisper failed, trying SpeechRecognition: {e}")
                    if SR_AVAILABLE:
                        extracted_text = transcribe_audio_sr(audio_path)
                    else:
                        raise e
            elif SR_AVAILABLE:
                extracted_text = transcribe_audio_sr(audio_path)
            else:
                raise Exception("No audio transcription libraries available")
        
        # Validate extracted text
        if not extracted_text or len(extracted_text.strip()) < 10:
            raise Exception("Could not extract enough text from the file. The file may be empty, corrupted, or contain no recognizable speech/text.")
        
        return extracted_text
    
    except Exception as e:
        raise e
    
    finally:
        # Cleanup files with proper retry logic
        gc.collect()  # Force garbage collection first
        time.sleep(0.1)  # Brief pause to ensure file handles are released
        
        if audio_path:
            safe_remove(audio_path)
        
        if file_path:
            safe_remove(file_path)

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
        
        # Check file size
        file.seek(0, os.SEEK_END)
        file_size = file.tell()
        file.seek(0)
        
        if file_size > MAX_FILE_SIZE:
            return jsonify({'error': f'File too large. Maximum size is 50MB'}), 400
        
        # Process file and extract text
        extracted_text = process_uploaded_file(file, file_type)
        
        # Check word count
        word_count = len(extracted_text.split())
        if word_count > 800:
            # Truncate to 800 words
            words = extracted_text.split()[:800]
            extracted_text = ' '.join(words)
            word_count = 800
            message = f'Successfully extracted {word_count} words from {file_type} (truncated to 800 words)'
        else:
            message = f'Successfully extracted {word_count} words from {file_type}'
        
        print(f"✅ {message}\n")
        
        return jsonify({
            'success': True,
            'text': extracted_text,
            'word_count': word_count,
            'message': message
        })
    
    except Exception as e:
        print(f"❌ Upload error: {e}\n")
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
    
    # Check dependencies
    print("\n📦 Checking dependencies...")
    print(f"  PDF: PyPDF2 ✓ | pdfplumber {'✓' if PDFPLUMBER_AVAILABLE else '✗'}")
    print(f"  Audio/Video: Whisper {'✓' if WHISPER_AVAILABLE else '✗'} | SpeechRecognition {'✓' if SR_AVAILABLE else '✗'}")
    print(f"  Audio conversion: pydub {'✓' if PYDUB_AVAILABLE else '✗'}")
    print(f"  Video processing: moviepy {'✓' if MOVIEPY_AVAILABLE else '✗'}")
    
    if not (WHISPER_AVAILABLE or SR_AVAILABLE):
        print("\n⚠️  WARNING: No audio transcription available!")
        print("   Install one of: pip install openai-whisper OR pip install SpeechRecognition")
    
    initialize_models()
    
    print("\n" + "="*70)
    print("✅ WEB APP READY!")
    print("="*70)
    print("\n🌐 Open: http://localhost:5000")
    print("📁 Supports: PDF, Audio (MP3/WAV), Video (MP4/AVI)")
    print("⌨️  Press Ctrl+C to stop\n")
    
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)