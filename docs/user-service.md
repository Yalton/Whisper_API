# On a processor, as a user service

A computer without a spare graphics card can run Parakeet on its processor.
The `parakeet-onnx` backend uses the same model exported to ONNX and needs
neither PyTorch nor NeMo. With 4 threads on a desktop processor a 5 s clip
takes about 0.4 s. These steps install it for one user, on Linux with
systemd, reachable only from the same computer. They need Python 3.12 or
newer, and no root.

1. Get the code, its packages and the model
   ([CC-BY-4.0](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx),
   660 MB):

   ```sh
   cd ~/.local/share && mkdir -p parakeet-onnx && cd parakeet-onnx
   git clone https://github.com/Yalton/Whisper_API.git app
   python3 -m venv venv
   venv/bin/pip install -r app/requirements-onnx.txt huggingface_hub
   venv/bin/hf download istupakov/parakeet-tdt-0.6b-v3-onnx \
     --revision 14bad591109f9512ad41f964d38c55b3c5d4a67e --local-dir model \
     config.json vocab.txt nemo128.onnx \
     encoder-model.int8.onnx decoder_joint-model.int8.onnx
   ```

2. Write the settings to `~/.config/parakeet-onnx/env`, readable only by you
   (`chmod 600`):

   ```sh
   AUTH_TOKEN=<a long random token>
   ASR_ONLY_BACKEND=parakeet-onnx
   ASR_HOST=127.0.0.1
   ASR_PORT=8004
   PARAKEET_ONNX_PATH=$HOME/.local/share/parakeet-onnx/model
   PARAKEET_ONNX_THREADS=4
   ```

3. Start it, now and at every login:

   ```sh
   systemctl --user enable --now ~/.local/share/parakeet-onnx/app/systemd/parakeet-onnx.service
   curl http://127.0.0.1:8004/health
   ```

The port opens once the model is loaded, about 8 seconds after the start. The
service restarts by itself, may use at most 3 GB of memory and is never moved
to swap. To update, run `git pull` in `app` and restart the service. To
remove it, run `systemctl --user disable --now parakeet-onnx` and delete the
two `parakeet-onnx` folders.

Note: the YouTube route needs `yt-dlp`, which
`requirements-onnx.txt` does not include; add it with
`venv/bin/pip install yt-dlp` if you use that route.