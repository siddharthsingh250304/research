import argparse, numpy as np, pandas as pd, torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="rnd_mse_model_final.pt")
    ap.add_argument("--input", default="run2/COLVAR_45D")
    ap.add_argument("--out",   default="run2/MSE_run2.txt")
    args = ap.parse_args()

    # 1) Load run2 COLVAR: time + 45 distances (whitespace-separated)
    df = pd.read_csv(args.input, comment="#", sep=r"\s+", header=None)
    t = df.iloc[:, 0].values.astype(np.float64)
    X = df.iloc[:, 1:].values.astype(np.float32)
    if X.shape[1] != 45:
        raise ValueError(f"Expected 45 features, got {X.shape[21]}")
    # 2) TorchScript load on CPU
    model = torch.jit.load(args.model, map_location="cpu")
    model.eval()

    # 3) Inference in chunks (avoid large allocations)
    xb = torch.from_numpy(X)
    with torch.no_grad():
        y = model(xb).squeeze(1).cpu().numpy()  # shape [N]
    # 4) Save time and MSE
    out = np.column_stack([t, y])
    np.savetxt(args.out, out, fmt="%.6f %.8f")

    # 5) Summary stats
    mean = float(np.mean(y))
    std  = float(np.std(y))
    p50  = float(np.percentile(y, 50.0))
    p95  = float(np.percentile(y, 95.0))
    print(f"N={y.size}  mean={mean:.8f}  std={std:.8f}  median={p50:.8f}  p95={p95:.8f}")

if __name__ == "__main__":
    main()
