# Matcha-TTS's model code (test H) needs three packages the recognizer image does not have. --no-deps keeps the
# image's torch, transformers and huggingface_hub; diffusers 0.25 is the version Matcha-TTS pins.
FROM british-phone-recognizer
RUN pip install --no-cache-dir --no-deps einops==0.8.0 conformer==0.3.2 diffusers==0.25.0 && pip install --no-cache-dir importlib_metadata regex pillow
