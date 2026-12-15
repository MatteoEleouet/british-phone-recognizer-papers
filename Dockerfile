# The research image: the application's pronunciation-bench GPU image (PyTorch 2.5.1 CUDA 12.4, Transformers 4.46.3, ONNX Runtime
# GPU) plus what the corpus and evaluation scripts need (espeak-ng for the French replay labels).
FROM pron-hf-base
RUN apt-get update && apt-get install -y --no-install-recommends espeak-ng && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir pandas==2.2.3 pyarrow==18.1.0 panphon==0.21.2
# Silero's voice activity detector, for its ONNX file only (web_set.py).
RUN pip install --no-cache-dir --no-deps silero-vad==5.1.2
# Matcha-TTS's modules (tts_counterfactual.py through matcha_model.py), as the former british-phone-recognizer-tts image had them.
RUN pip install --no-cache-dir --no-deps einops==0.8.0 conformer==0.3.2 diffusers==0.25.0 && pip install --no-cache-dir importlib_metadata==10.2.0 pillow==13.0.0
