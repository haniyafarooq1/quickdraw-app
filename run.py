#!/usr/bin/env python3
# run.py — Flask app using the trained CNN checkpoint
import numpy as np
from PIL import Image
import base64
from io import BytesIO
import time
import json
import sys
from collections import OrderedDict

# ensure parent folder on path so we can import build_model
sys.path.insert(0, '../')

# image utils (your improved file)
import image_utils
from image_utils import crop_image, normalize_image, convert_to_rgb, convert_to_np

# plotting (used for debug images)
import matplotlib.pyplot as plt
import plotly
import plotly.graph_objects as go

# Flask
from flask import Flask, render_template, request

# PyTorch and model loader
import torch
from torch import nn
import torch.nn.functional as F

# Try to import the loader created in build_model.py (alias if function name differs)
try:
    from build_model import load_model as load_trainer_model
except Exception:
    # If the import fails we'll call load_model from build_model directly later
    from build_model import load_model as load_trainer_model

# Dictionary with label codes (same as training)
label_dict = {
    0: 'cannon', 1: 'eye', 2: 'face', 3: 'nail', 4: 'pear',
    5: 'piano', 6: 'radio', 7: 'spider', 8: 'star', 9: 'sword'
}

# Flask app
app = Flask(__name__)

# --- Load the trained model (robust to different load_model signatures) ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# model hyperparams used when saving/loading
INPUT_SIZE = 784
HIDDEN_SIZES = [128, 100, 64]
OUTPUT_SIZE = 10
CHECKPOINT_PATH = '../checkpoint.pth'  # adjust path if your checkpoint is elsewhere (app/checkpoint.pth)

def _load_checkpoint():
    """
    Simple model loading with correct architecture
    """
    from simple_conv_nn import SimpleCNN
    
    # Create model with the correct architecture
    model = SimpleCNN()  # No parameters needed
    
    # Load the state dict
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    print("Model loaded successfully!")

    # Add this debug line:
    print(f"Model loaded from: {CHECKPOINT_PATH}")
    print(f"Model device: {next(model.parameters()).device}")
    return model

# load model once at startup
model = _load_checkpoint()

# --- Prediction helper (expects image numpy 28x28 with values in ~0..1) ---
def get_prediction(model, input_np):
    """
    input_np: 28x28 numpy array (float32)
    Returns: (label_idx:int, label_name:str, probs: numpy array shape (1,10))
    """
    # Ensure the image matches training data format
    arr = input_np.astype('float32')
    
    # Debug: print image stats
    print(f"Image range: {arr.min():.3f} to {arr.max():.3f}")
    print(f"Image mean: {arr.mean():.3f}")
    
    # The model expects black background with white drawings (inverted from web drawing)
    # If the web drawing is black on white, we need to invert it
    if arr.mean() > 0.5:  # If mostly white (web drawing)
        arr = 1.0 - arr   # Invert to black background with white drawing
        print("Image inverted to match training format")
    
    # Reshape into (1,1,28,28)
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # -> (1,1,28,28)
    tensor = tensor.to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).cpu().numpy()

    label_idx = int(probs.argmax(axis=1)[0])
    label_name = label_dict[label_idx]
    
    # Debug: print probabilities
    print(f"Prediction: {label_name}")
    print(f"Top 3 probabilities:")
    top3_idx = np.argsort(probs[0])[-3:][::-1]
    for idx in top3_idx:
        print(f"  {label_dict[idx]}: {probs[0][idx]:.3f}")
    
    return label_idx, label_name, probs

# --- Visualization helper (same as original, adapted) ---
def view_classify(img, preds):
    preds = preds.squeeze()
    fig, (ax1, ax2) = plt.subplots(figsize=(6,9), ncols=2)
    # img may be 28x28 numpy
    ax1.imshow(img.squeeze(), cmap='gray')
    ax1.axis('off')
    ax2.barh(np.arange(len(preds)), preds)
    ax2.set_aspect(0.1)
    ax2.set_yticks(np.arange(len(preds)))
    ax2.set_yticklabels(list(label_dict.values()), size='small')
    ax2.set_title('Class Probability')
    ax2.set_xlim(0, 1.1)
    plt.tight_layout()
    ts = time.time()
    plt.savefig('prediction' + str(ts) + '.png')

# --- Routes ---
@app.route('/')
@app.route('/index')
def index():
    return render_template('index.html')

@app.route('/go/<dataURL>')
def pred(dataURL):
    """
    Prediction route. Receives a base64-encoded image string from the frontend,
    decodes & preprocesses it the same way as training, runs the model, and
    returns the hook.html template with results.
    """

    # decode base64 from the client ('._-' => '+/=' replacement used by original client)
    dataURL = dataURL.replace('.', '+').replace('_', '/').replace('-', '=')
    image_b64_str = dataURL
    byte_data = base64.b64decode(image_b64_str)
    image_data = BytesIO(byte_data)
    img = Image.open(image_data)

    # convert to RGBA (original pipeline expects RGBA)
    img = img.convert("RGBA")

    # preprocess using your image_utils functions (crop, normalize, convert RGB)
    image_cropped = crop_image(img)               # crops & resizes to 28x28 (improved)
    image_normalized = normalize_image(image_cropped)
    img_rgb = convert_to_rgb(image_normalized)    # convert RGBA->RGB if needed
    image_np = convert_to_np(img_rgb)             # returns 28x28 numpy (values ~0..1)

    # ensure correct dtype
    image_np = image_np.astype('float32')

    # get prediction
    label_idx, label_name, preds = get_prediction(model, image_np)
    print(f"This is a {label_name} (label {label_idx})")

    # save classification plot for debugging
    view_classify(image_np, preds)

    # prepare plotly graph
    graphs = [{
        'data': [
            go.Bar(
                x = preds.ravel().tolist(),
                y = list(label_dict.values()),
                orientation = 'h'
            )
        ],
        'layout': {
            'title': 'Class Probabilities',
            'yaxis': {'title': "Classes"},
            'xaxis': {'title': "Probability"}
        }
    }]

    ids = ["graph-{}".format(i) for i, _ in enumerate(graphs)]
    graphJSON = json.dumps(graphs, cls=plotly.utils.PlotlyJSONEncoder)

    # render response — keep "result" naming compatible with original templates
    return render_template(
        'hook.html',
        result = label_name,  # show class name on hook page
        ids = ids,
        graphJSON = graphJSON,
        dataURL = dataURL
    )

def main():
    app.run(host='0.0.0.0', port=3001, debug=True)

if __name__ == '__main__':
    main()

