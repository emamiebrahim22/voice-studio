# Voice Studio

Local Persian narration for short videos. Version 0.2.0 adds a local FP32 checkpoint loader. Speech synthesis is planned.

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
