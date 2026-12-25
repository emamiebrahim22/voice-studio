# Voice Studio

Local Persian narration for short videos. Version 0.3.0 includes local reference voice synthesis.

## Windows setup

Run in PowerShell with Python 3.10 or newer and Git installed.

    git clone https://github.com/emamiebrahim22/voice-studio.git D:/AI/VoiceStudio
    cd D:/AI/VoiceStudio
    python check_setup.py

Keep recordings, model files, secrets and generated speech outside version control. Only explicitly listed source files and docs are tracked by default. Review staged changes before pushing.

## Test the loader in Git Bash

Use the existing Python 3.11 virtual environment with the community VibeVoice package, NumPy, psutil, PyTorch CPU and Accelerate. Put the original C1Tech/VibeVoice_Persian_TTS safetensors, index and configuration under models/VibeVoice-Persian. See CONTEXT.md for versions.

    source .venv/Scripts/activate
    python -X faulthandler -u model_loader.py

Expect shared weights and CPU LOAD OK for this checkpoint. The process exits after testing. To keep the model in memory, call load_model() from your application. This test produces no audio.

## Generate speech with a reference

Use the configured environment above with soundfile installed. Cache the Qwen tokenizer under cache/huggingface before starting. The CLI sets HF_HUB_OFFLINE=1. Keep your authorized mono 24 kHz WAV locally as Ebrahim_deep_ref.wav or specify --ref.

    python -u narrate.py
    python -u narrate.py --long
    python -u narrate.py --text-file script.txt --ref voice.wav

The default runs a short example. The longer Persian example ends with «البته ممکنه اشتباه هم بکنه». Check the ending, pauses, pronunciation and consistency before use. Each run creates a timestamped WAV in outputs. Custom UTF-8 scripts use the same 600-token generation cap as the long test. Split longer material manually.

The repository excludes recordings, credentials, caches, generated files and checkpoints. Only use voices with permission.
