import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from model import CharacterGPT


def main():
    parser = argparse.ArgumentParser(description="Sample from a trained character GPT.")
    parser.add_argument("model_dir", type=Path, help="Directory containing the model files")
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--tokens", type=int, default=256, help="Number of new characters")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    chars = json.loads((args.model_dir / "vocab.json").read_text(encoding="utf-8"))
    char_to_id = {char: index for index, char in enumerate(chars)}
    if not args.prompt:
        parser.error("--prompt must contain at least one character")
    if args.tokens < 0:
        parser.error("--tokens must be nonnegative")
    unsupported = sorted(set(args.prompt) - char_to_id.keys())
    if unsupported:
        parser.error(f"characters outside the model vocabulary: {unsupported!r}")

    device = torch.device(args.device)
    model = CharacterGPT(**config)
    model.load_state_dict(load_file(args.model_dir / "model.safetensors"))
    model.to(device).eval()
    torch.manual_seed(args.seed)
    prompt_ids = [char_to_id[char] for char in args.prompt]
    context = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = model.generate(context, args.tokens)[0].tolist()
    print("".join(chars[index] for index in output))


if __name__ == "__main__":
    main()
