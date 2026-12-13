"""Minimal standalone training example for the exported WeaselLM model."""
import torch
from model import WeaselLMModel

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = WeaselLMModel().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
vocab_size = model.embed.num_embeddings
for step in range(1, 11):
    x = torch.randint(0, vocab_size, (4, 64), device=device)
    opt.zero_grad(set_to_none=True)
    _, loss, _ = model(x, labels=x)
    loss.backward()
    opt.step()
    print(f'step {step:02d} | loss={loss.item():.4f}')
