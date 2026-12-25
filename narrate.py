"""Local Persian narration. Use only voices you have permission to use."""
import argparse
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
SHORT = "سلام دوستان، امروز می‌خوایم با هم یاد بگیریم که یادگیری ماشین چیه و چطور کار می‌کنه."
LONG = (
    "تا حالا فکر کردی کامپیوتر چطور گربه رو از سگ تشخیص می‌ده؟ "
    "فرض کن هزاران عکس گربه و سگ بهش نشون می‌دیم و روی هر عکس، اسم حیوان رو می‌نویسیم. "
    "مدل از این مثال‌ها الگوهایی یاد می‌گیره. "
    "حالا اگه یه عکس تازه بهش بدیم که قبلاً ندیده، می‌تونه حدس بزنه توی عکس چه حیوونیه. "
    "البته ممکنه اشتباه هم بکنه."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--long", action="store_true", help="Run the longer Persian test")
    source.add_argument("--text-file", type=Path, help="Local UTF-8 script")
    parser.add_argument("--ref", type=Path, default=ROOT / "Ebrahim_deep_ref.wav")
    args = parser.parse_args()
    text = LONG if args.long else SHORT
    if args.text_file:
        text = " ".join(args.text_file.read_text(encoding="utf-8-sig").split())
    if not text or not args.ref.is_file():
        parser.error("Provide nonempty text and a local reference WAV using --ref")

    os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "huggingface"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "2"
    import numpy as np
    import psutil
    import soundfile as sf
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    from model_loader import DEFAULT, load_model
    from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor

    voice, rate = sf.read(args.ref, dtype="float32")
    if rate != 24000 or voice.ndim != 1 or not voice.size or not np.isfinite(voice).all() or not voice.any():
        parser.error("Reference must be non-silent mono 24 kHz audio")
    processor = VibeVoiceProcessor.from_pretrained(str(DEFAULT))
    model = load_model()
    model.set_ddpm_inference_steps(num_steps=20)
    inputs = processor(
        text=["Speaker 1: " + text], voice_samples=[[voice]],
        return_tensors="pt", return_attention_mask=True,
    )
    print("Generating with 2 CPU threads and 20 diffusion steps...", flush=True)
    start = time.perf_counter()
    with torch.no_grad():
        result = model.generate(
            **inputs, cfg_scale=1.5, tokenizer=processor.tokenizer,
            generation_config={"do_sample": False},
            max_new_tokens=600 if args.long or args.text_file else 200,
        )
    elapsed = time.perf_counter() - start
    if result.speech_outputs is None or result.speech_outputs[0] is None:
        raise RuntimeError("Model returned no speech")
    audio = result.speech_outputs[0].float().cpu().squeeze().numpy()
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all() or not audio.any():
        raise RuntimeError("Invalid or silent output")
    folder = ROOT / "outputs"
    folder.mkdir(exist_ok=True)
    label = "custom" if args.text_file else ("long" if args.long else "short")
    path = folder / f"{label}_{time.strftime('%Y%m%d_%H%M%S')}.wav"
    with path.open("xb") as stream:
        sf.write(stream, audio, 24000, format="WAV", subtype="PCM_16")
    print("Saved:", path)
    print(f"Generation: {elapsed:.2f}s | Audio: {audio.size/24000:.2f}s")
    print(f"Available RAM: {psutil.virtual_memory().available/2**30:.2f} GiB")
    print("Listen through the last word to check for truncation.")


if __name__ == "__main__":
    main()
