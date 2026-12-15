# Image for the external phone recognizers (METHODOLOGY.md §4.2): the research image plus lhotse (ZIPA's filterbank
# front end) and ESPnet (POWSM), with PyTorch upgraded to 2.6: ESPnet loads checkpoints with weights_only=True, which is
# only a safety boundary from PyTorch 2.6 on (CVE-2025-32434). Kept separate so the research image, used by the running
# queues, never changes. numpy, transformers, huggingface-hub and scipy are pinned so pip cannot replace them.
FROM british-phone-recognizer
RUN pip freeze | grep -iE "^(numpy|transformers|scipy|onnxruntime-gpu|soundfile|huggingface[-_]hub|tokenizers|safetensors)==" > /tmp/pins.txt \
 && pip install --no-cache-dir "torch==2.6.0" "torchaudio==2.6.0" --index-url https://download.pytorch.org/whl/cu124 \
 && pip freeze | grep -iE "^(torch|torchaudio)==" >> /tmp/pins.txt \
 && pip install --no-cache-dir -c /tmp/pins.txt lhotse espnet espnet_model_zoo
