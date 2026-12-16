"""Compare FLAN first-step logits with the Transformers checkpoint loader.

Use separate processes to keep memory bounded. See OPENBOOK.md.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from openbook_prepare import FLAN, check, load_flan, prompt, read, verify


def reference(model_dir):
    """Load an independent state dict via the standard T5 loader."""
    import torch
    from transformers import AutoConfig, T5ForConditionalGeneration

    verify(model_dir, FLAN)
    path = model_dir / "model.safetensors"
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(length))
    header.pop("__metadata__", None)
    # The checkpoint header ends off a four-byte boundary. Use byte offsets
    # and copy each array to an aligned buffer before conversion.
    state = {}
    for name, info in header.items():
        start, stop = info["data_offsets"]
        shape = tuple(info["shape"])
        check(info["dtype"] == "F32" and stop - start == 4 * np.prod(shape), "layout")
        a = np.memmap(path, dtype="<f4", mode="r", offset=8 + length + start, shape=shape)
        state[name] = torch.from_numpy(np.array(a)).bfloat16()
        del a
    model = T5ForConditionalGeneration.from_pretrained(
        None, state_dict=state, config=AutoConfig.from_pretrained(model_dir, local_files_only=True),
        dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True,
    ).eval()
    for name, data in model.state_dict().items():
        key = "shared.weight" if name.endswith("embed_tokens.weight") else name
        check(torch.equal(data, state[key]), f"reference weight mismatch: {name}")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reference", "mapped"))
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    import torch
    from transformers import AutoTokenizer

    torch.set_num_threads(12)
    torch.set_num_interop_threads(1)
    folder = args.work
    model_dir = folder / "flan"
    _, rows, _, _ = read(folder, "rank")
    model = reference(model_dir) if args.mode == "reference" else load_flan(model_dir, "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    batch = tokenizer([prompt(row, []) for row in rows[:8]], padding=True, return_tensors="pt")
    with torch.inference_mode():
        result = model(**batch, decoder_input_ids=torch.zeros((8, 1), dtype=torch.long),
                       output_hidden_states=True, use_cache=False)
        logits = result.logits[:, 0, :].float().numpy()
    check(logits.shape == (8, 32128) and np.isfinite(logits).all(), "reference logits")
    fingerprint = hashlib.sha256(logits.astype("<f4", copy=False).tobytes()).hexdigest()
    target = folder / "first-eight.npy"
    if args.mode == "reference":
        np.save(target, logits, allow_pickle=False)
    else:
        check(np.array_equal(np.load(target, allow_pickle=False), logits), "logit mismatch")
    print(args.mode, fingerprint)


if __name__ == "__main__":
    main()
