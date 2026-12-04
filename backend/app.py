import os

from flask import Flask, request, jsonify
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch # Import torch to potentially move model to GPU if available

app = Flask(__name__)

# --- Configuration ---
# Allowed image extensions for security
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
# Max file size for uploads (e.g., 16 MB)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# --- AI Model Loading ---
# Determine the device to run the model on (GPU if available, else CPU)
# device = "cuda" if torch.cuda.is_available() else "cpu" # For GPU, uncomment this line
device = "cpu" # For simplicity and to ensure it runs on all laptops

# Load the BLIP processor and model
# This will download the model weights the first time it runs.
# It might take a moment.
print(f"Loading BLIP model on {device}...")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)
print("BLIP model loaded successfully!")

# --- Helper Function for Allowed Files ---
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# --- API Route for Image Captioning ---
@app.route('/caption', methods=['POST'])
def generate_caption():
    # Check if a file part is in the request
    if 'image' not in request.files:
        return jsonify({'error': 'No image file part in the request'}), 400

    file = request.files['image']

    # Check if no file was selected
    if file.filename == '':
        return jsonify({'error': 'No selected image file'}), 400

    # Process the file if it's allowed. Decode from the request stream directly
    # so concurrent requests never share or overwrite temporary filenames.
    if file and allowed_file(file.filename):
        try:
            with Image.open(file.stream) as uploaded_image:
                raw_image = uploaded_image.convert('RGB')

            inputs = processor(raw_image, return_tensors="pt").to(device)
            out = model.generate(**inputs)
            caption = processor.decode(out[0], skip_special_tokens=True)
            return jsonify({'caption': caption}), 200

        except Exception:
            app.logger.exception("Caption generation failed")
            return jsonify({'error': 'Failed to generate caption'}), 500
    else:
        return jsonify({'error': 'File type not allowed or no file provided'}), 400

# --- Basic Route (keep the old one or remove, but it's good for testing server status) ---
@app.route('/')
def index():
    return jsonify(message="Image Captioning Backend is running!")

if __name__ == '__main__':
    app.run(debug=os.getenv("FLASK_DEBUG") == "1", port=5000) # Enable debug only with explicit local opt-in