import argparse, random, os
import numpy as np
import torch, torch.nn as nn
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader

def set_seed(seed=1234):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

class MLP(nn.Module):
    def __init__(self, in_dim=45, hidden=64, out_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim)
        )
    def forward(self, x): return self.net(x)

class RND_MSE_Module(nn.Module):
    def __init__(self, mean, std, in_dim=45, hidden=64, out_dim=16):
        super().__init__()
        self.teacher = MLP(in_dim, hidden, out_dim)
        self.student = MLP(in_dim, hidden, out_dim)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        # store normalization stats as buffers for TorchScript inference
        self.register_buffer("x_mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("x_std",  torch.as_tensor(std,  dtype=torch.float32))
    def forward(self, x):
        x = (x - self.x_mean) / self.x_std
        t = self.teacher(x)
        s = self.student(x)
        return torch.mean((t - s) ** 2, dim=1, keepdim=True)  # shape [N,1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="COLVAR_45D")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default="rnd_mse_model_final.pt")
    ap.add_argument("--normalize", action="store_true", help="Z-score features using training set stats")
    args = ap.parse_args()

    set_seed(args.seed)

    # Load time + 45 distances (columns 1..45 are features)
    # Prefer sep=r"\s+" over deprecated delim_whitespace
    df = pd.read_csv(args.input, comment="#", sep=r"\s+", header=None)
    X = df.iloc[:, 1:].values.astype(np.float32)
    if X.shape[1] != 45:
        raise ValueError(f"Expected 45 features, got {X.shape[1]}")

    # Compute training mean/std if requested; clamp std for stability
    if args.normalize:
        mean = X.mean(axis=0).astype(np.float32)
        std = np.clip(X.std(axis=0), 1e-8, None).astype(np.float32)
    else:
        mean = np.zeros(45, dtype=np.float32)
        std = np.ones(45, dtype=np.float32)

    data = torch.from_numpy(X)
    loader = DataLoader(TensorDataset(data), batch_size=args.batch, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RND_MSE_Module(mean, std).to(device)
    opt = torch.optim.Adam(model.student.parameters(), lr=args.lr)

    model.train()
    for epoch in range(1, args.epochs + 1):
        tot, n = 0.0, 0
        for (xb,) in loader:
            xb = xb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = model(xb).mean()
            loss.backward()
            opt.step()
            tot += loss.item(); n += 1
        print(f"Epoch {epoch:03d}  loss {tot/max(n,1):.8f}")

    # Export CPU TorchScript for PLUMED
    print("\nSaving TorchScript model for PLUMED ...")
    model.eval()
    model_cpu = model.to("cpu")
    example = torch.randn(1, 45, dtype=torch.float32)
    traced = torch.jit.trace(model_cpu, example)
    traced.save(args.out)
    print(f"Saved TorchScript to {args.out}")


if __name__ == "__main__":
    main()