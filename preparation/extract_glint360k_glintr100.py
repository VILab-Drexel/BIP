"""Extract glintr100 embeddings from Glint360K tar shards."""
import os
import glob
import argparse
import tarfile
import io
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context

import numpy as np
import onnxruntime as ort
from PIL import Image
from tqdm import tqdm


def _decode_one(item):
    """Decode a labeled JPEG to 112 by 112 RGB pixels, returning None on failure."""
    stem, jpg_bytes, cls = item
    try:
        img = Image.open(io.BytesIO(jpg_bytes)).convert('RGB')
        if img.size != (112, 112):
            img = img.resize((112, 112), Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8), cls
    except Exception:
        return None


def load_shard_parallel(tar_path, pool, chunksize=256):
    """Read one tar shard and return decoded RGB images with their identity labels."""
    # Read tar members sequentially to avoid seeks on network storage.
    cls_map = {}
    jpg_items = []
    with tarfile.open(tar_path, mode='r|') as tf:
        for member in tf:
            if not member.isfile():
                continue
            f = tf.extractfile(member)
            if f is None:
                continue
            data = f.read()
            name = member.name
            stem = name.rsplit('.', 1)[0]
            if name.endswith('.cls'):
                cls_map[stem] = int(data.decode().strip())
            elif name.endswith('.jpg'):
                jpg_items.append((stem, data))

    tasks = [(s, d, cls_map[s]) for s, d in jpg_items if s in cls_map]
    if not tasks:
        return np.zeros((0, 112, 112, 3), dtype=np.uint8), np.zeros(0, dtype=np.int64)

    results = pool.map(_decode_one, tasks, chunksize=chunksize)
    imgs = []
    labels = []
    for r in results:
        if r is not None:
            imgs.append(r[0])
            labels.append(r[1])

    if not imgs:
        return np.zeros((0, 112, 112, 3), dtype=np.uint8), np.zeros(0, dtype=np.int64)
    return np.stack(imgs, axis=0), np.asarray(labels, dtype=np.int64)


def preprocess_batch_u8(batch_u8):
    """Convert uint8 RGB images to NCHW float32 in the range [-1, 1]."""
    batch = batch_u8.astype(np.float32)
    batch = (batch - 127.5) / 127.5
    return np.ascontiguousarray(batch.transpose(0, 3, 1, 2))


def extract_features_from_u8(images_u8, labels, session, input_name, batch_size=256):
    all_features = []
    for start in range(0, len(images_u8), batch_size):
        end = min(start + batch_size, len(images_u8))
        batch_input = preprocess_batch_u8(images_u8[start:end])
        out = session.run(None, {input_name: batch_input})[0]
        all_features.append(out)

    features = np.concatenate(all_features, axis=0) if all_features else np.zeros((0, 512), dtype=np.float32)
    return features, labels


def merge_shards(shard_dir, output_path):
    shard_files = sorted(glob.glob(os.path.join(shard_dir, 'glint360k_train-*.npz')))
    if not shard_files:
        print(f"No shard files found in {shard_dir}")
        return

    all_features = []
    all_labels = []
    total = 0
    for sp in shard_files:
        d = np.load(sp)
        all_features.append(d['features'])
        all_labels.append(d['labels'])
        total += d['features'].shape[0]
    print(f"  merging {len(shard_files)} shard files, total {total:,} samples")

    features = np.concatenate(all_features, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    np.savez(output_path, features=features, labels=labels)
    print(f"\nMerged: {features.shape[0]:,} samples")
    print(f"Features shape: {features.shape}")
    print(f"Norm mean: {np.linalg.norm(features[:1000], axis=1).mean():.3f}")
    print(f"Saved -> {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--glint_dir', default='data/Glint360k/')
    parser.add_argument('--onnx_path',
                        default='./models/antelopev2/glintr100.onnx')
    parser.add_argument('--output_path',
                        default='data/glint360k_glintr100_features/glint360k_glintr100_features.npz')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--num_workers', type=int, default=1,
                        help='Number of GPU workers (used to split shards). NOT CPU decode workers.')
    parser.add_argument('--worker_id', type=int, default=0)
    parser.add_argument('--merge_only', action='store_true')
    parser.add_argument('--decode_procs', type=int, default=16,
                        help='Number of CPU processes for parallel JPEG decoding.')
    args = parser.parse_args()

    output_dir = os.path.dirname(args.output_path)
    shard_dir = os.path.join(output_dir, 'shards')
    os.makedirs(shard_dir, exist_ok=True)

    if args.merge_only:
        merge_shards(shard_dir, args.output_path)
        return

    shards = sorted(glob.glob(os.path.join(args.glint_dir, 'glint360k_train-*.tar')))
    print(f"Total shards: {len(shards)}")

    my_shards = [s for i, s in enumerate(shards) if i % args.num_workers == args.worker_id]
    print(f"Worker {args.worker_id}/{args.num_workers}: {len(my_shards)} shards")

    print(f"Loading glintr100 from {args.onnx_path}")
    if "CUDAExecutionProvider" in ort.get_available_providers() and hasattr(ort, "preload_dlls"):
        ort.preload_dlls(directory="")
    session = ort.InferenceSession(
        args.onnx_path,
        providers=['CUDAExecutionProvider', 'CPUExecutionProvider'],
    )
    print(f"Execution provider: {session.get_providers()[0]}")
    input_name = session.get_inputs()[0].name
    print(f"  input: {input_name}, shape={session.get_inputs()[0].shape}")

    todo = []
    for shard_path in my_shards:
        shard_name = os.path.basename(shard_path).replace('.tar', '')
        out_path = os.path.join(shard_dir, f'{shard_name}.npz')
        if not os.path.exists(out_path):
            todo.append((shard_path, out_path))
    print(f"  pending: {len(todo)}/{len(my_shards)} shards (already-done skipped)")
    if not todo:
        pass

    # Spawn decoder workers so they do not inherit the ONNX Runtime session.
    ctx = get_context('spawn')
    with ctx.Pool(processes=args.decode_procs) as pool, \
         ThreadPoolExecutor(max_workers=1) as prefetch:

        def _load(sp):
            return load_shard_parallel(sp, pool)

        # Decode the next shard while the current shard runs through glintr100.
        future = prefetch.submit(_load, todo[0][0]) if todo else None

        for i, (shard_path, out_path) in enumerate(tqdm(todo, desc=f"w{args.worker_id}", ncols=100)):
            images_u8, labels = future.result()

            if i + 1 < len(todo):
                future = prefetch.submit(_load, todo[i + 1][0])

            if len(images_u8) == 0:
                np.savez(out_path, features=np.zeros((0, 512), dtype=np.float32),
                         labels=np.zeros(0, dtype=np.int64))
                continue

            features, labels_arr = extract_features_from_u8(
                images_u8, labels, session, input_name, batch_size=args.batch_size,
            )

            # Publish the shard only after NumPy finishes writing it.
            tmp_base = out_path + '.tmp'
            np.savez(tmp_base, features=features, labels=labels_arr)
            os.replace(tmp_base + '.npz', out_path)

    shard_files = sorted(glob.glob(os.path.join(shard_dir, '*.npz')))
    total = sum(np.load(p)['features'].shape[0] for p in shard_files)
    print(f"\nWorker {args.worker_id}: {len(shard_files)} shard files, {total:,} samples total")
    print(f"Shard dir -> {shard_dir}")
    print(f"Run with --merge_only to produce {args.output_path}")


if __name__ == '__main__':
    main()
