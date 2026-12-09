"""Average glintr100 embeddings by identity label."""
import argparse
import time
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input',
                   default='data/glint360k_glintr100_features/glint360k_glintr100_features.npz')
    p.add_argument('--output',
                   default='data/glint360k_glintr100_features/centroids.npy')
    p.add_argument('--normalize_samples', action='store_true', default=False,
                   help='L2-normalize each sample before averaging (angular centroid).')
    p.add_argument('--chunk', type=int, default=1_000_000)
    args = p.parse_args()

    print(f"Loading {args.input} ...")
    t0 = time.time()
    d = np.load(args.input, mmap_mode='r')
    features = d['features']
    labels = np.asarray(d['labels'])
    N, D = features.shape
    print(f"  features: {N:,} x {D},  loaded in {time.time()-t0:.1f}s")

    unique_labels = np.unique(labels)
    n_ids = len(unique_labels)
    label_map = {old: new for new, old in enumerate(unique_labels)}
    mapped = np.array([label_map[l] for l in labels], dtype=np.int64)
    print(f"  unique identities: {n_ids:,}")

    sums = np.zeros((n_ids, D), dtype=np.float64)
    counts = np.zeros(n_ids, dtype=np.int64)

    t0 = time.time()
    for start in range(0, N, args.chunk):
        end = min(start + args.chunk, N)
        x = np.asarray(features[start:end], dtype=np.float64)
        if args.normalize_samples:
            norms = np.linalg.norm(x, axis=1, keepdims=True)
            np.maximum(norms, 1e-12, out=norms)
            x /= norms
        idx = mapped[start:end]
        np.add.at(sums, idx, x)
        np.add.at(counts, idx, 1)
        elapsed = time.time() - t0
        print(f"  {end:>10,}/{N:,}   ({elapsed/60:.1f} min)")

    centroids = (sums / np.maximum(counts[:, None], 1)).astype(np.float32)

    norms = np.linalg.norm(centroids, axis=1)
    print(f"\nCentroids: {centroids.shape}")
    print(f"  norms: mean={norms.mean():.3f}, std={norms.std():.3f}, "
          f"min={norms.min():.3f}, max={norms.max():.3f}")
    print(f"  samples-per-id: mean={counts.mean():.1f}, median={np.median(counts):.0f}, "
          f"min={counts.min()}, max={counts.max()}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, centroids)
    print(f"\nSaved -> {args.output}")


if __name__ == '__main__':
    main()
