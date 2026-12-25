"""Offline FP32 loading for the three-shard Persian VibeVoice checkpoint."""
import json
import math
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from accelerate import init_empty_weights

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "models" / "VibeVoice-Persian"
HEAD = "lm_head.weight"
EMBED = "model.language_model.embed_tokens.weight"


def available():
    return psutil.virtual_memory().available / 2**30


def read_weights(folder):
    index = json.loads((folder / "model.safetensors.index.json").read_text("utf8"))
    mapping = index["weight_map"]
    weights = {}
    for name in sorted(set(mapping.values())):
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("Invalid shard name")
        print("Reading", name, flush=True)
        with (folder / name).open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size <= 100_000_000:
                raise ValueError("Invalid header length")
            header = json.loads(stream.read(size))
            for key, spec in header.items():
                if key == "__metadata__":
                    continue
                if key in weights or mapping.get(key) != name:
                    raise ValueError(f"Index mismatch for {key}")
                begin, end = spec["data_offsets"]
                shape = spec["shape"]
                count = math.prod(shape)
                if (spec["dtype"] != "F32" or begin < 0 or end - begin != 4 * count
                        or any(dim < 0 for dim in shape)):
                    raise ValueError(f"Invalid or non-FP32 tensor {key}")
                if available() < 1.5 + (end - begin) / 2**30:
                    raise MemoryError("Close unused apps and retry")
                stream.seek(8 + size + begin)
                data = np.fromfile(stream, dtype="<f4", count=count)
                if data.size != count:
                    raise EOFError(f"Short read for {key}")
                weights[key] = torch.from_numpy(data.reshape(shape))
        print(f"Available RAM: {available():.2f} GiB", flush=True)
    if weights.keys() != mapping.keys():
        raise ValueError("Checkpoint is missing indexed tensors")
    return weights


def load_model(folder=DEFAULT):
    from vibevoice.modular.modeling_vibevoice_inference import (
        VibeVoiceForConditionalGenerationInference as Model,
    )
    folder = Path(folder)
    config = Model.config_class.from_pretrained(str(folder), local_files_only=True)
    with init_empty_weights():
        model = Model(config)
    weights = read_weights(folder)
    result = model.load_state_dict(weights, strict=False, assign=True)
    if set(result.missing_keys) - {HEAD} or result.unexpected_keys:
        raise RuntimeError(str(result))
    model.tie_weights()
    embedding = model.model.language_model.embed_tokens.weight
    if HEAD in result.missing_keys:
        if EMBED not in weights or model.lm_head.weight is not embedding:
            raise RuntimeError("Missing output weight was not tied to the input")
    for name, tensor in (*model.named_parameters(), *model.named_buffers()):
        if tensor.device.type != "cpu":
            raise RuntimeError(f"{name} remains on {tensor.device}")
    print("Shared input/output weight:", model.lm_head.weight is embedding)
    return model.eval()


if __name__ == "__main__":
    start = time.perf_counter()
    print(f"Before loading: {available():.2f} GiB available")
    model = load_model()
    print(f"CPU LOAD OK in {time.perf_counter()-start:.2f}s")
    print(f"After loading: {available():.2f} GiB available")
