"""Fit PCA to gallery embeddings or centroids. Rows of Vt are ordered by decreasing variance."""
import argparse
import time
from pathlib import Path

import numpy as np


def streaming_mean_and_gram(features, chunk=500_000, normalize=True):
    """Compute the mean and sample covariance in two passes, optionally normalizing each row."""
    N, D = features.shape

    t0 = time.time()
    mean = np.zeros(D, dtype=np.float64)
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        x = np.asarray(features[start:end], dtype=np.float64)
        if normalize:
            norms = np.linalg.norm(x, axis=1, keepdims=True)
            np.maximum(norms, 1e-12, out=norms)
            x /= norms
        mean += x.sum(axis=0)
        print(f"  mean pass: {end:>10,}/{N:,}  ({(time.time()-t0)/60:.1f} min)")
    mean /= N

    t0 = time.time()
    scatter = np.zeros((D, D), dtype=np.float64)
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        x = np.asarray(features[start:end], dtype=np.float64)
        if normalize:
            norms = np.linalg.norm(x, axis=1, keepdims=True)
            np.maximum(norms, 1e-12, out=norms)
            x /= norms
        x -= mean
        scatter += x.T @ x
        print(f"  scatter pass: {end:>10,}/{N:,}  ({(time.time()-t0)/60:.1f} min)")

    cov = scatter / (N - 1)
    return mean.astype(np.float32), cov, N


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input',
                   default='data/glint360k_glintr100_features/centroids.npy')
    p.add_argument('--output',
                   default='data/glint360k_glintr100_features/pca.npz')
    p.add_argument('--chunk', type=int, default=1_000_000,
                   help='Rows per streaming chunk')
    p.add_argument('--no_normalize', action='store_true',
                   help='Skip L2 normalization (compute raw PCA instead of angular).')
    args = p.parse_args()

    print(f"Loading features from {args.input} ...")
    t0 = time.time()
    if args.input.endswith('.npy'):
        features = np.load(args.input, mmap_mode='r')
    else:
        d = np.load(args.input, mmap_mode='r')
        features = d['features' if 'features' in d.files else 'embeddings']
    N, D = features.shape
    print(f"  features: {features.shape} {features.dtype}   ({time.time()-t0:.1f}s)")

    normalize = not args.no_normalize
    print(f"\nStreaming mean + covariance (chunk={args.chunk:,}, "
          f"L2 normalize={normalize}) ...")
    mean_vec, cov, N_check = streaming_mean_and_gram(
        features, chunk=args.chunk, normalize=normalize,
    )
    assert N_check == N
    print(f"  mean vec norm: {np.linalg.norm(mean_vec):.4f}")
    print(f"  cov matrix: {cov.shape}, trace={np.trace(cov):.6f}  "
          f"(total variance of unit-vec data; 1.0 means perfectly spread)")

    print(f"\nEigendecomposition of {D}x{D} covariance ...")
    t0 = time.time()
    eigvals_asc, eigvecs_asc = np.linalg.eigh(cov)
    order = np.argsort(-eigvals_asc)
    eigvals = eigvals_asc[order]
    eigvecs = eigvecs_asc[:, order]
    # Roundoff can give a zero-variance direction a small negative eigenvalue.
    variances = np.clip(eigvals, 0, None).astype(np.float32)
    Vt = eigvecs.T.astype(np.float32)
    singular_values = np.sqrt(variances * max(N - 1, 1))
    cumvar = np.cumsum(variances) / max(variances.sum(), 1e-12)
    print(f"  eigh done ({time.time()-t0:.1f}s)")
    print(f"  top 5 variances: {variances[:5]}")
    print(f"  variance @ k=50:  {cumvar[49]*100:.2f}%")
    print(f"  variance @ k=100: {cumvar[99]*100:.2f}%")
    print(f"  variance @ k=200: {cumvar[199]*100:.2f}%")

    print(f"\nSaving to {args.output} ...")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        mean_vec=mean_vec,
        Vt=Vt,
        singular_values=singular_values,
        variances=variances,
        cumvar=cumvar.astype(np.float32),
    )
    print(f"  saved.")


if __name__ == '__main__':
    main()
