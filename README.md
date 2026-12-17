# nanoGPT on Tiny Shakespeare

A character-level language modeling project based on Andrej Karpathy’s [Let’s build GPT tutorial](https://www.youtube.com/watch?v=kCc8FmEb1nY). It includes a bigram baseline, a plain PyTorch transformer trainer, and the Weights & Biases trainer used for the released weights.

## Training results

![Training and validation cross-entropy loss from step 0 to step 5,000](docs/results/training-loss.png)

![Validation loss from step 2,000 onward, with the minimum at step 4,000 and the final value at step 5,000](docs/results/validation-loss-detail.png)

| Checkpoint | Training loss | Validation loss |
| --- | ---: | ---: |
| Step 0 | 4.2846 | 4.2823 |
| Step 4,000 (lowest validation loss) | 1.1181 | **1.4760** |
| Step 5,000 (final) | **1.0484** | 1.4890 |

The plots use the saved training log. Each point averages cross-entropy over 200 randomly sampled batches from its split. Validation loss reached its lowest recorded value at step 4,000 and rose slightly as training loss continued to fall.

## Generate text

Install Python 3.12 and [uv](https://docs.astral.sh/uv/), then run these commands from the repository root. The model repository is private and requires access through Hugging Face.

```sh
uv sync --locked
uvx --from huggingface_hub hf auth login
uvx --from huggingface_hub hf download PritamcodesAGI/nanogpt README.md config.json vocab.json model.safetensors --local-dir weights
uv run --locked python main.py weights --prompt 'ROMEO:' --tokens 100
```

The default device is CPU. Use `--device cuda` on a CUDA machine. Prompts use the 65-character training vocabulary from `vocab.json`.

## Train

```sh
uv run --locked python bigram.py
uv run --locked python gpt.py
WANDB_MODE=offline uv run --locked --extra wandb python gpt_v2_wandb.py
```

Each line runs a separate experiment. Launch from the repository root so the scripts can read `data/input.txt`. GPT training selects CUDA when available and otherwise uses CPU. Both GPT trainers write to `checkpoints/` and can overwrite `checkpoints/final.pt`. Move any training outputs you want to keep before switching trainers.

The bundled [Tiny Shakespeare corpus](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt) uses a sorted character vocabulary. The scripts split the text in order, with 90% for training and 10% for validation.

## Checkpoints

The [Hugging Face model repository](https://huggingface.co/PritamcodesAGI/nanogpt) includes the recommended step-4,000 weights at the root, the step-5,000 final weights, earlier snapshots, and the smaller 32-dimensional experiment.
