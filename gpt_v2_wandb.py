import os
import time

import torch
import wandb

from model import CharacterGPT

# Hyperparameters: preserving your chosen configuration
batch_size = 64
block_size = 256
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
device = "cuda" if torch.cuda.is_available() else "cpu"
eval_iters = 200
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.2

# Reproducibility
torch.manual_seed(1337)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(1337)

# Data
with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

def encode(s):
    return [stoi[c] for c in s]

def decode(tokens):
    return "".join(itos[i] for i in tokens)

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    source = train_data if split == "train" else val_data
    ix = torch.randint(len(source) - block_size, (batch_size,))
    x = torch.stack([source[i : i + block_size] for i in ix])
    y = torch.stack([source[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss():
    model.eval()
    results = {}
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        results[split] = losses.mean().item()
    model.train()
    return results

config = {
    "batch_size": batch_size,
    "block_size": block_size,
    "max_iters": max_iters,
    "eval_interval": eval_interval,
    "learning_rate": learning_rate,
    "eval_iters": eval_iters,
    "n_embd": n_embd,
    "n_head": n_head,
    "n_layer": n_layer,
    "dropout": dropout,
    "vocab_size": vocab_size,
    "device": device,
    "dataset": "tinyshakespeare-character-level",
}

run = wandb.init(
    project="nanogpt-char-level",
    name="gpt-384emb-6head-6layer",
    config=config,
)

model = CharacterGPT(
    vocab_size=vocab_size,
    block_size=block_size,
    n_embd=n_embd,
    n_head=n_head,
    n_layer=n_layer,
    dropout=dropout,
).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

def save_checkpoint(iteration, filename):
    os.makedirs("checkpoints", exist_ok=True)
    checkpoint_path = os.path.join("checkpoints", filename)
    torch.save(
        {
            "iteration": iteration,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "chars": chars,
        },
        checkpoint_path,
    )
    print(f"Saved checkpoint: {checkpoint_path}", flush=True)

start_time = time.time()
best_val_loss = float("inf")

try:
    for iteration in range(max_iters):
        if iteration % eval_interval == 0:
            losses = estimate_loss()
            elapsed = time.time() - start_time
            print(
                f"step {iteration}: train loss {losses['train']:.4f}, "
                f"val loss {losses['val']:.4f}, elapsed {elapsed:.1f}s",
                flush=True,
            )
            wandb.log(
                {
                    "iteration": iteration,
                    "train/loss": losses["train"],
                    "val/loss": losses["val"],
                    "time/elapsed_seconds": elapsed,
                },
                step=iteration,
            )

            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                save_checkpoint(iteration, "best.pt")

            # Periodic checkpoint; this also creates a usable checkpoint at step 0.
            save_checkpoint(iteration, f"step_{iteration}.pt")

        xb, yb = get_batch("train")
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # Final metrics after all optimizer updates.
    final_losses = estimate_loss()
    elapsed = time.time() - start_time
    print(
        f"final: train loss {final_losses['train']:.4f}, "
        f"val loss {final_losses['val']:.4f}, elapsed {elapsed:.1f}s",
        flush=True,
    )
    wandb.log(
        {
            "iteration": max_iters,
            "train/loss": final_losses["train"],
            "val/loss": final_losses["val"],
            "time/elapsed_seconds": elapsed,
        },
        step=max_iters,
    )

    # Save before autoregressive generation, so the checkpoint is available
    # even if generation takes a while.
    save_checkpoint(max_iters, "final.pt")

    model.eval()
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    generated = model.generate(context, max_new_tokens=10000)
    generated_text = decode(generated[0].tolist())
    with open("result.txt", "w", encoding="utf-8") as f:
        f.write(generated_text)
    print("\n--- Generated sample (first 10000 tokens) ---\n")
    print(generated_text)
    wandb.log({"generated/sample": wandb.Html(f"<pre>{generated_text}</pre>")})

finally:
    wandb.finish()
