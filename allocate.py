"""Allocate virtual identities using neighbor repulsion and variance-weighted PCA noise."""
import argparse
import os
import time
import numpy as np
import torch
import torch.nn.functional as F


def build_nn_index_gpu(r_all, K=10, chunk=5000):
    """Compute the K nearest gallery neighbors of each identity."""
    device = r_all.device
    N = r_all.shape[0]
    nn_indices = torch.zeros(N, K, dtype=torch.long, device=device)
    nn_cos = torch.zeros(N, K, dtype=torch.float32, device=device)
    print(f"Building {K}-NN index for {N:,} centroids ({device}) ...")
    t0 = time.time()
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        sims = r_all[start:end] @ r_all.T
        # Exclude each centroid from its own neighbor list.
        sims[torch.arange(end - start, device=device), torch.arange(start, end, device=device)] = -2.0
        topk_cos, topk_idx = sims.topk(K, dim=1)
        nn_indices[start:end] = topk_idx
        nn_cos[start:end] = topk_cos
        if (start // chunk) % 10 == 0 and start > 0:
            print(f"  {end:>7,}/{N:,}  ({(time.time()-t0)/60:.1f} min)")
    print(f"  Done ({(time.time()-t0)/60:.1f} min)")
    return nn_indices, nn_cos


def compute_repulsion_directions_batch(r_all, nn_indices, temperature=0.1):
    """Point away from the softmax-weighted mean of each centroid's nearest neighbors."""
    N, K = nn_indices.shape
    nn_centroids = r_all[nn_indices]
    cos_sims = torch.bmm(nn_centroids, r_all.unsqueeze(2)).squeeze(2)
    distances = 1.0 - cos_sims
    logits = -distances / temperature
    logits -= logits.max(dim=1, keepdim=True).values
    weights = torch.softmax(logits, dim=1)
    weighted_centroid = (weights.unsqueeze(2) * nn_centroids).sum(dim=1)
    z_star = -weighted_centroid
    z_star = F.normalize(z_star, dim=1)
    return z_star


def generate_batch(r_batch, z_star_batch, Vt, sigmas, alpha, kappa, rng_np):
    """Perturb each repulsion direction along the PCA axes, then normalize the candidate."""
    B = r_batch.shape[0]
    D = Vt.shape[0]
    device = r_batch.device

    eta = torch.from_numpy(
        rng_np.standard_normal((B, D)).astype(np.float32)
    ).to(device)
    pca_noise = (eta * sigmas.unsqueeze(0)) @ Vt

    z = z_star_batch + kappa * pca_noise
    z = F.normalize(z, dim=1)

    s = r_batch + alpha * z
    s = F.normalize(s, dim=1)
    return s


def _max_cos_chunked(s_batch, ref, chunk=100000):
    """Compute the maximum cosine per candidate in blocks of reference vectors."""
    M = ref.shape[0]
    out = torch.full((s_batch.shape[0],), -2.0, device=s_batch.device,
                     dtype=s_batch.dtype)
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        sims = s_batch @ ref[s:e].T
        out = torch.maximum(out, sims.max(dim=1).values)
    return out


def hard_check_batch(s_batch, r_all, v_accepted, tau, chunk=100000):
    """Return the collision-free mask and each candidate's maximum gallery cosine."""
    max_cos_real = _max_cos_chunked(s_batch, r_all, chunk=chunk)
    passed = max_cos_real < tau

    if v_accepted is not None and v_accepted.shape[0] > 0:
        max_cos_virt = _max_cos_chunked(s_batch, v_accepted, chunk=chunk)
        passed &= (max_cos_virt < tau)

    return passed, max_cos_real


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pca',
                   default='data/glint360k_glintr100_features/pca.npz')
    p.add_argument('--source',
                   default='data/glint360k_glintr100_features/centroids.npy')
    p.add_argument('--out_dir',
                   default='outputs/identities')
    p.add_argument('--alpha', type=float, default=4.0)
    p.add_argument('--kappa', type=float, default=5.0,
                   help='Weight of PCA noise relative to the repulsion direction (default: %(default)s).')
    p.add_argument('--K', type=int, default=10,
                   help='Number of nearest gallery identities used to compute repulsion (default: %(default)s).')
    p.add_argument('--temperature', type=float, default=0.1)
    p.add_argument('--tau', type=float, default=0.391)
    p.add_argument('--n', type=int, default=None)
    p.add_argument('--max_retries', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--tag', type=str, default='bip')
    p.add_argument('--gen_batch', type=int, default=5000,
                   help='Batch size for candidate generation and checking.')
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    print(f"Loading PCA from {args.pca} ...")
    pca = np.load(args.pca)
    Vt = torch.from_numpy(pca['Vt'].astype(np.float32)).to(device)
    variances = pca['variances'].astype(np.float32)
    sigmas = torch.from_numpy(np.sqrt(np.maximum(variances, 0))).to(device)
    D = Vt.shape[0]

    print(f"Loading source identities from {args.source} ...")
    src = np.load(args.source).astype(np.float32)
    src_norms = np.linalg.norm(src, axis=1)
    r_all_np = src / np.maximum(src_norms[:, None], 1e-12)
    r_all = torch.from_numpy(r_all_np).to(device)
    N_src = r_all.shape[0]
    print(f"  {N_src:,} centroids")

    if not (0 < args.K < N_src):
        p.error('--K must be positive and smaller than the gallery size')
    if args.gen_batch < 1 or args.max_retries < 1 or (args.n is not None and args.n < 1):
        p.error('--gen_batch, --max_retries and --n must be positive')
    if src.ndim != 2 or Vt.shape != (src.shape[1], src.shape[1]) or sigmas.shape != (src.shape[1],):
        p.error('gallery and PCA dimensions must match')
    if not np.isfinite(src).all() or np.any(src_norms <= 0) or not torch.isfinite(Vt).all() or not torch.isfinite(sigmas).all():
        p.error('gallery and PCA must be finite, with nonzero gallery vectors')
    if args.temperature <= 0 or not -1 < args.tau <= 1:
        p.error('temperature must be positive and tau must be in (-1, 1]')

    nn_indices, _ = build_nn_index_gpu(r_all, K=args.K)

    print("Computing repulsion directions ...")
    t0 = time.time()
    z_star_all = compute_repulsion_directions_batch(
        r_all, nn_indices, temperature=args.temperature)
    print(f"  Done ({time.time()-t0:.1f}s)")

    rng = np.random.default_rng(args.seed)
    N = args.n if args.n is not None else N_src
    if N > N_src:
        order = np.concatenate([np.arange(N_src), rng.integers(0, N_src, N - N_src)])
        rng.shuffle(order)
    else:
        order = rng.permutation(N_src)[:N]

    print(f"\nGenerating {N:,} novel identities ...")
    print(f"  alpha={args.alpha}, kappa={args.kappa}, K={args.K}, "
          f"tau={args.tau}, batch={args.gen_batch}")

    print(f"Allocating {device} buffer: {N*D*4/1e9:.2f} GB ...")
    v_accepted_t = torch.empty(N, D, device=device, dtype=torch.float32)
    source_idx_t = torch.empty(N, device=device, dtype=torch.int64)
    max_cos_t = torch.empty(N, device=device, dtype=torch.float32)
    n_accepted = 0
    n_total_retries = 0
    n_failed = 0
    t0 = time.time()

    ptr = 0
    while ptr < N:
        batch_end = min(ptr + args.gen_batch, N)
        batch_src_idx = order[ptr:batch_end]
        B = len(batch_src_idx)

        r_batch = r_all[batch_src_idx]
        z_star_batch = z_star_all[batch_src_idx]

        remaining_src = batch_src_idx.copy()
        remaining_r = r_batch.clone()
        remaining_z_star = z_star_batch.clone()

        n_remaining = B
        for retry in range(args.max_retries):
            if n_remaining == 0:
                break

            s_batch = generate_batch(
                remaining_r, remaining_z_star,
                Vt, sigmas, args.alpha, args.kappa, rng)

            passed, mc_real = hard_check_batch(
                s_batch, r_all, v_accepted_t[:n_accepted], args.tau)

            # Reject both candidates in a colliding pair within this batch.
            passed_idx = torch.where(passed)[0]
            if len(passed_idx) > 1:
                passed_s = s_batch[passed_idx]
                self_sim = passed_s @ passed_s.T
                self_sim.fill_diagonal_(-2.0)
                self_max = self_sim.max(dim=1).values
                intra_ok = self_max < args.tau
                passed[passed_idx] = intra_ok

            new_passed = torch.where(passed)[0]
            k = len(new_passed)
            if k > 0:
                v_accepted_t[n_accepted:n_accepted + k] = s_batch[new_passed]
                rsrc = torch.as_tensor(remaining_src, device=device,
                                       dtype=torch.int64)
                source_idx_t[n_accepted:n_accepted + k] = rsrc[new_passed]
                max_cos_t[n_accepted:n_accepted + k] = mc_real[new_passed]
                n_accepted += k

            failed = torch.where(~passed)[0]
            n_remaining = len(failed)
            if n_remaining == 0:
                break
            remaining_r = remaining_r[failed]
            remaining_z_star = remaining_z_star[failed]
            remaining_src = remaining_src[failed.cpu().numpy()]
            n_total_retries += n_remaining

        n_failed += n_remaining

        ptr = batch_end
        if (ptr % 10000 == 0) or ptr >= N:
            elapsed = (time.time() - t0) / 60
            print(f"  {ptr:>7,}/{N:,}  accepted={n_accepted:,}  "
                  f"failed={n_failed}  retries={n_total_retries}  "
                  f"({elapsed:.1f} min)", flush=True)

    elapsed = (time.time() - t0) / 60
    print(f"\nDone in {elapsed:.1f} min")
    print(f"  Accepted: {n_accepted:,}/{N:,}")
    print(f"  Failed: {n_failed}")
    print(f"  Total retries: {n_total_retries}")

    print(f"\nTransferring {n_accepted:,} accepted to CPU ...")
    t_save = time.time()
    s_unit = v_accepted_t[:n_accepted].cpu().numpy()
    source_idx = source_idx_t[:n_accepted].cpu().numpy()
    max_cos_arr = max_cos_t[:n_accepted].cpu().numpy()
    print(f"  transfer: {time.time()-t_save:.1f}s")
    s_raw = s_unit * src_norms[source_idx, None]

    if not n_accepted:
        raise SystemExit('No candidates passed the threshold within the retry budget.')

    sr_cos = (s_unit * r_all_np[source_idx]).sum(axis=1)
    print(f"cos(s, its own r): mean={sr_cos.mean():.4f}, std={sr_cos.std():.4f}")
    print(f"max_cos_to_real:   mean={max_cos_arr.mean():.4f}, max={max_cos_arr.max():.4f}")

    out_path = os.path.join(args.out_dir,
                            f'novel_ids_a{args.alpha:.2f}_{args.tag}.npz')
    print(f"Saving to {out_path} ...")
    t_save = time.time()
    np.savez(out_path,
             s_raw=s_raw,
             source_idx=source_idx,
             max_cos_to_real=max_cos_arr,
             alpha=np.float32(args.alpha),
             kappa=np.float32(args.kappa),
             K=np.int32(args.K),
             temperature=np.float32(args.temperature),
             tau=np.float32(args.tau),
             method='repulsion_v6')
    print(f"  save: {time.time()-t_save:.1f}s")
    print(f"  shape: {s_raw.shape}, file: {os.path.getsize(out_path)/1e9:.2f} GB")
    print("  (s_unit dropped; recover: s_unit = s_raw / np.linalg.norm(s_raw, axis=1, keepdims=True))")


if __name__ == '__main__':
    main()
