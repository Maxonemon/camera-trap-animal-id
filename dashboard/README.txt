DASHBOARD — Who is in the photo?

1. Install (once):
   pip install streamlit onnxruntime pillow numpy pandas

2. The model (model.onnx, the ResNet-50 of the class project) and config.json
   (class names + confidence threshold) are already in this folder.

3. Run:
   streamlit run app.py
   A page opens in the browser. Upload camera-trap photos.

It works offline and without a GPU (CPU only).
