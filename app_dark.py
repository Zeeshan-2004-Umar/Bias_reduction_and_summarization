"""
Dark Theme Flask App with Streaming Animation
Fixed to use the correct BiasDetector import
"""

from flask import Flask, render_template, request, jsonify, Response
import torch
from models import BiasDetector  # Use the regular BiasDetector
from models.real_debiaser import RealDebiaser
import json
import time

app = Flask(__name__)

# Global models
detector = None
debiaser = None

def initialize_models():
    """Initialize models once at startup"""
    global detector, debiaser
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Initializing models on {device}...")
    
    # Initialize detector (will use ML models if available, else rule-based)
    detector = BiasDetector(device=device)
    debiaser = RealDebiaser(device=device)
    
    print("✅ Models ready!\n")

@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index_dark.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    """Analyze text and return INPUT bias scores"""
    try:
        data = request.json
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({'error': 'Please enter some text'}), 400
        
        # Check length
        word_count = len(text.split())
        if word_count > 800:
            return jsonify({'error': f'Text too long ({word_count} words). Maximum is 800 words.'}), 400
        
        print(f"\n📊 Analyzing INPUT text ({word_count} words)...")
        
        # Detect bias IN THE INPUT TEXT
        bias_scores = detector.detect_all_biases(text)
        
        # Prepare response with INPUT bias scores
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
        
        print(f"✅ INPUT Analysis complete! Overall bias: {bias_scores['overall']:.1%}\n")
        
        return jsonify(result)
    
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/generate_summary', methods=['POST'])
def generate_summary():
    """Generate UNBIASED summary with streaming"""
    # Get data BEFORE creating the generator (fixes request context error)
    data = request.json
    text = data.get('text', '').strip()
    max_length = int(data.get('max_length', 150))
    min_length = int(data.get('min_length', 60))
    bias_score = float(data.get('bias_score', 0.5))
    
    def generate():
        try:
            print(f"\n🛡️ Generating unbiased summary (input bias was {bias_score:.1%})...")
            
            # Generate UNBIASED summary
            summary = debiaser.generate_unbiased_summary(
                text,
                bias_score,
                max_length=max_length,
                min_length=min_length
            )
            
            print(f"✅ Generated unbiased summary ({len(summary.split())} words)")
            
            # Send summary word by word for animation effect
            words = summary.split()
            for i, word in enumerate(words):
                chunk = {
                    'word': word,
                    'is_last': i == len(words) - 1,
                    'total_words': len(words)
                }
                yield f"data: {json.dumps(chunk)}\n\n"
                time.sleep(0.05)  # Small delay for animation effect
        
        except Exception as e:
            print(f"❌ Generation error: {e}")
            import traceback
            traceback.print_exc()
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
    
    return Response(generate(), mimetype='text/event-stream')

if __name__ == '__main__':
    print("="*70)
    print("🚀 STARTING DARK THEME BIAS MITIGATION APP")
    print("="*70)
    
    # Initialize models
    initialize_models()
    
    print("\n" + "="*70)
    print("✅ WEB APP READY!")
    print("="*70)
    print("\n🌐 Open your browser and go to:")
    print("   http://localhost:5000")
    print("\n⌨️  Press Ctrl+C to stop the server\n")
    
    # Run Flask app
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)