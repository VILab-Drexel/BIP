<h2 align="center">Non-Colliding Biometric Identities for Digital Entities: Geometry, Capacity, and Million-Scale Virtual Identity Provisioning</h2>
<p align="center"><b>NeurIPS 2026 Oral</b> &nbsp;·&nbsp; <a href="https://arxiv.org/abs/2605.18238">Paper</a> &nbsp;·&nbsp; <a href="https://vilab-group.com/project/bip/">Project page</a></p>

<p align="center"><img src="https://arxiv.org/html/2605.18238v2/virtualid_fig1_v7.png" width="100%" alt="Digital entities need virtual face identities that do not collide with enrolled real people. BIP allocates them in the unclaimed gaps of the real face manifold, and GapGen renders them as face images."></p>

## Abstract

Biometric Identity Provisioning (BIP) assigns face embeddings to digital entities. Given a gallery of enrolled people, BIP samples candidate identities and accepts each one only if its similarity to every enrolled person and previously accepted identity falls below a chosen threshold. GapGen renders these embeddings as portraits.

## Installation

```bash
conda create -n bip python=3.10 -y
conda activate bip
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

If you extract features from raw Glint360K images, also install ONNX Runtime.

```bash
pip install onnxruntime-gpu==1.23.2
```

## Downloads and file paths

Download `gapgen.bin` and the two Glint360K reference files from Google Drive: [gapgen.bin](https://drive.google.com/file/d/1Z8sXBH_5pteXyAWjdzr87_HvIBqc8IiB/view?usp=sharing), [centroids.npy](https://drive.google.com/file/d/17XGtMgrBobzcHD31LtVLNsVafPXH0TQq/view?usp=sharing), and [pca.npz](https://drive.google.com/file/d/1NtdQmZvZaRq763KhJqHqXUm_eQm1Yvj-/view?usp=sharing). For rendering, also download InstantID’s **IdentityNet**. InstantID distributes its weights in a folder named `ControlNetModel`. [IdentityNet weights](https://huggingface.co/InstantX/InstantID/tree/main/ControlNetModel)

Place the files under the BIP repository root.

```text
BIP/
├── README.md
├── render.py
├── checkpoints/
│   ├── gapgen.bin
│   └── ControlNetModel/
│       ├── config.json
│       └── diffusion_pytorch_model.safetensors
└── data/
    └── glint360k_glintr100_features/
        ├── centroids.npy
        └── pca.npz
```

Option A1 uses the two Glint360K reference files. The renderer downloads [RealVisXL](https://huggingface.co/SG161222/RealVisXL_V5.0) on first use, or accepts a local directory via `--base_model`.

To extract features from raw Glint360K images (Option A2), save the ArcFace encoder at `models/antelopev2/glintr100.onnx`. [Download glintr100.onnx](https://huggingface.co/spaces/InstantX/InstantID/resolve/5853f77c868ede89c06a9ea8db85589b5f0a1ecc/models/antelopev2/glintr100.onnx?download=true)

## Usage

Run the commands from the BIP repository root.

### Generate virtual embeddings

`--alpha` sets the perturbation strength. Candidates must have cosine similarity below `--tau` to every enrolled and previously accepted identity.

**Option A · Full Glint360K gallery.** Generate virtual embeddings against all 360,232 enrolled identities. Set `--n` to the number of virtual identities you want.

**A1 · Use the prepared files.** Download `centroids.npy` and `pca.npz` from [Downloads and file paths](#downloads-and-file-paths), place them at the listed paths, and go straight to the allocation command below.

<details>
<summary>A2 · Build the two reference files from raw Glint360K images</summary>

Place all `glint360k_train-*.tar` shards in `data/Glint360k/` and the ArcFace encoder at `models/antelopev2/glintr100.onnx`. The Glint360K experiment fits PCA on image embeddings and uses per-identity centroids for allocation. [Glint360K shards](https://huggingface.co/datasets/yayoimizuha/Glint360k)

```bash
python preparation/extract_glint360k_glintr100.py \
  --onnx_path models/antelopev2/glintr100.onnx

python preparation/extract_glint360k_glintr100.py --merge_only

python preparation/compute_centroids_glintr100.py

python preparation/fit_pca.py \
  --input data/glint360k_glintr100_features/glint360k_glintr100_features.npz
```

</details>

After either A1 or A2, run the allocation command to generate your own virtual embeddings.

```bash
python allocate.py \
  --source data/glint360k_glintr100_features/centroids.npy \
  --pca data/glint360k_glintr100_features/pca.npz \
  --alpha 4.0 \
  --tau 0.391 \
  --n 1000 \
  --out_dir outputs/glint360k
```

**Option B · Your own gallery.** Save one raw 512-dimensional `glintr100` embedding per image in `features` and its identity label in `labels`, in `data/gallery_features.npz`. Fit PCA on your gallery's identity centroids.

```bash
python preparation/compute_centroids_glintr100.py \
  --input data/gallery_features.npz \
  --output outputs/my_identities/gallery.npy

python preparation/fit_pca.py \
  --input outputs/my_identities/gallery.npy \
  --output outputs/my_identities/gallery_pca.npz

python allocate.py \
  --source outputs/my_identities/gallery.npy \
  --pca outputs/my_identities/gallery_pca.npz \
  --alpha 4.0 \
  --tau 0.391 \
  --n 1000 \
  --out_dir outputs/my_identities
```

### Render your virtual identities

Pass the NPZ file saved by `allocate.py` to `render.py`. This example renders the first virtual identity.

```bash
python render.py \
  --checkpoint checkpoints/gapgen.bin \
  --npz_files outputs/glint360k/novel_ids_a4.00_bip.npz \
  --out_dir outputs/glint360k/portraits \
  --n 1
```

If you used your own gallery, replace `outputs/glint360k/` with `outputs/my_identities/` in both paths. If you changed `--alpha`, use the filename printed by `allocate.py`. Omit `--n 1` to render all identities.

## Acknowledgments

We thank the authors of [InstantID](https://github.com/InstantID/InstantID) for sharing their code and pretrained models.

## Citation

```bibtex
@article{ji2026non,
  title={Non-Colliding Biometric Identities for Digital Entities: Geometry, Capacity, and Million-Scale Virtual Identity Provisioning},
  author={Ji, Yuyang and Shen, Yixuan and Jain, Anil and Liu, Xiaoming and Liu, Feng},
  journal={arXiv preprint arXiv:2605.18238},
  year={2026}
}
```
