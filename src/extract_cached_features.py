"""Cache frozen-backbone 7x7 feature maps once, so fusion heads can be trained
repeatedly (3 seeds x many configs) in a controlled, identical-budget comparison.

Backbones are frozen exactly as in SpatialHybridModel:
  Swin-Tiny  -> 768 x 7 x 7
  ResNet-50  -> 2048 x 7 x 7
  EfficientNet-B3 -> 384 x 7 x 7 (bilinear to 7x7; identity at 224)
Concatenated: 3200 x 7 x 7, stored float16.

Outputs (Round 2/experiments/results/cached_features):
  train_feats.npy (Ntrain,3200,7,7) float16 memmap
  test_feats.npy  (Ntest,3200,7,7)  float16 memmap
  train_labels.npy, test_labels.npy, train_paths.json, test_paths.json
  split.json (fixed stratified split indices; split_seed=12345)
"""
import os, sys, json, time
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = r"C:\Users\Raza-SEAGUARD\Downloads\Brain_Tumor_XAI"
sys.path.insert(0, os.path.join(ROOT, "Round 1", "Analysis", "BTScan_repo", "src"))
from train_model import SpatialHybridModel  # noqa: E402

OUT = os.path.join(ROOT, "Round 2", "experiments", "results", "cached_features")
os.makedirs(OUT, exist_ok=True)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def stratified_split(targets, val_frac=0.15, seed=12345):
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    train, val = [], []
    for c in np.unique(targets):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_frac))
        val.extend(idx[:n_val].tolist())
        train.extend(idx[n_val:].tolist())
    return sorted(train), sorted(val)


@torch.no_grad()
def extract(model, loader, n, path, device):
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(n, 3200, 7, 7))
    i = 0
    t0 = time.time()
    for bi, (imgs, _) in enumerate(loader):
        imgs = imgs.to(device, non_blocking=True)
        f_swin = model.swin(imgs)[-1].permute(0, 3, 1, 2)
        f_res = model.resnet(imgs)
        f_eff = model.efficient(imgs)[-1]
        f_eff = torch.nn.functional.interpolate(f_eff, size=f_swin.shape[-2:], mode="bilinear", align_corners=False)
        feat = torch.cat([f_swin, f_res, f_eff], dim=1)
        b = feat.shape[0]
        mm[i:i + b] = feat.detach().cpu().numpy().astype(np.float16)
        i += b
        if bi % 20 == 0:
            print(f"  batch {bi} {i}/{n} {time.time()-t0:.1f}s", flush=True)
    mm.flush()
    assert i == n, (i, n)
    print("saved", path, f"{time.time()-t0:.1f}s", flush=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    train_ds = datasets.ImageFolder(os.path.join(ROOT, "Round 1", "Dataset", "Training"), transform=tf)
    test_ds = datasets.ImageFolder(os.path.join(ROOT, "Round 1", "Dataset", "Testing"), transform=tf)
    print("classes", train_ds.classes, "train", len(train_ds), "test", len(test_ds), flush=True)

    model = SpatialHybridModel(num_classes=4, use_swin=True, use_resnet=True,
                               use_efficient=True, fusion_type="sf1").to(device).eval()

    # Use the released full-SF-1 checkpoint's backbone weights (including BatchNorm
    # running statistics) so cached features reproduce the released model, not just
    # fresh ImageNet weights. Backbone keys match; fusion/classifier keys are ignored.
    ckpt = os.path.join(ROOT, "Round 1", "Analysis", "ablation_results", "models", "full_sf1_best.pth")
    if os.path.exists(ckpt):
        sd = torch.load(ckpt, map_location=device)
        bb = {k: v for k, v in sd.items() if k.startswith(("swin.", "resnet.", "efficient."))}
        missing, unexpected = model.load_state_dict(bb, strict=False)
        print("loaded backbone weights from", ckpt, "| backbone keys", len(bb), flush=True)
        print("non-backbone missing (expected fusion/classifier):",
              [k for k in missing if not k.startswith(("swin.", "resnet.", "efficient."))][:8], flush=True)
    model.eval()

    bs = 32
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=0)

    extract(model, train_loader, len(train_ds), os.path.join(OUT, "train_feats.npy"), device)
    extract(model, test_loader, len(test_ds), os.path.join(OUT, "test_feats.npy"), device)

    train_labels = np.array([y for _, y in train_ds.samples], dtype=np.int64)
    test_labels = np.array([y for _, y in test_ds.samples], dtype=np.int64)
    np.save(os.path.join(OUT, "train_labels.npy"), train_labels)
    np.save(os.path.join(OUT, "test_labels.npy"), test_labels)
    json.dump([p for p, _ in train_ds.samples], open(os.path.join(OUT, "train_paths.json"), "w"))
    json.dump([p for p, _ in test_ds.samples], open(os.path.join(OUT, "test_paths.json"), "w"))

    tr_idx, va_idx = stratified_split(train_labels, 0.15, 12345)
    json.dump(dict(train_idx=tr_idx, val_idx=va_idx, split_seed=12345,
                   note="fixed stratified split reused for all cached-feature runs"),
              open(os.path.join(OUT, "split.json"), "w"))
    print("train/val/test", len(tr_idx), len(va_idx), len(test_ds), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
