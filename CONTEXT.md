# Project handoff

Build a local Persian narration tool for Windows. Start on CPU because dedicated GPU memory is limited. Evaluate C1Tech/VibeVoice_Persian_TTS with a short consented sample before committing to a backend. The standard Transformers and Accelerate loading paths both crashed on Windows in torch.storage. The underlying cause is unconfirmed. A NumPy prototype loaded 1,204 FP32 tensors in 9.54 seconds. The missing lm_head.weight was followed by zero meta parameters after tying. The packaged v0.2.0 loader confirmed tied weights on Windows in 15.81 seconds.

Prototype environment: Python 3.11, torch and torchaudio 2.8.0+cpu, numpy 1.26.4, transformers 4.51.3, accelerate 1.6.0, safetensors 0.8.0. The 1.5 GiB reserve is a precaution, not a guarantee.

Keep downloads and caches on the project drive. Verify offline generation after setup. Review model terms before publishing audio. Update this file and the changelog at each milestone.

## Synthesis milestone

Persian tokenizer round-trip passed. A short manual run using a warm, slightly lower-pitched reference produced 6.27 seconds of audio. The speaker rated similarity, naturalness, pronunciation and delivery 9/10 each. This is subjective feedback on one clip. Settings were 20 diffusion steps, CFG 1.5, seed 42 and two CPU threads. Test the packaged offline CLI with --long on Windows next. Record elapsed time, available RAM, temperatures and whether the last sentence is complete.
