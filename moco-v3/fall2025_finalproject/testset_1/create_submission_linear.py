"""
python create_submission_linear.py   --data_dir ./data   --checkpoint /scratch/zh2025/workspace/lejepa/checkpoints/checkpoint_epoch_280.pth   --arch vit_base   --resolution 96   --batch_size 64   --num_workers 4   --C_list  0.03, 0.1, 1, 5, 10   --output submission.csv   --device cuda --pooling_strategy 1 --top_k 5 --concat_cls --mode submit --use_sklearn
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
import torchvision.transforms as T

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

THIS_DIR = Path(__file__).resolve().parent
MOCO_ROOT = THIS_DIR.parent.parent / "moco-v3"
sys.path.append(str(MOCO_ROOT))
import sys
sys.path.append("/scratch/zh2025/workspace/moco-v3/")
import vits


class TorchLinearClassifier:
    def __init__(self, input_dim, num_classes, device="cuda"):
        self.device = device
        self.model = nn.Linear(input_dim, num_classes).to(device)
        self.input_dim = input_dim
        self.num_classes = num_classes

    def fit(self, X_train, y_train, epochs=100, lr=1e-3, weight_decay=0, batch_size=4096):
        print(batch_size)
        X_tensor = torch.tensor(X_train, dtype=torch.float32)
        y_tensor = torch.tensor(y_train, dtype=torch.long)
        
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.CrossEntropyLoss()
        
        self.model.train()
        pbar = tqdm(range(epochs), desc="Training Linear Classifier")
        for epoch in pbar:
            epoch_loss = 0.0
            num_samples = 0
            for batch_X, batch_y in loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * batch_X.size(0)
                num_samples += batch_X.size(0)
            
            if num_samples > 0:
                pbar.set_postfix({"loss": f"{epoch_loss / num_samples:.4f}"})

    def predict(self, X):
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X_tensor)
            preds = torch.argmax(outputs, dim=1)
        return preds.cpu().numpy()

    def score(self, X, y):
        preds = self.predict(X)
        return np.mean(preds == y)


class FeatureExtractor:
    """MoCo ViT encoder wrapper that returns CLS embeddings."""

    def __init__(self, checkpoint_path, arch="vit_base", device="cuda", img_size=96, patch_size=8, use_patch=False, pooling_strategy=0, top_k=1, concat_cls=False):
        self.device = device
        self.arch = arch
        self.img_size = img_size
        self.patch_size = patch_size
        self.use_patch = use_patch
        self.pooling_strategy = pooling_strategy
        self.top_k = top_k
        self.concat_cls = concat_cls

        print(f"[FeatureExtractor] building encoder arch={arch}, img_size={img_size}, patch_size={patch_size} ...")
        self.encoder = vits.__dict__[arch](img_size=self.img_size, patch_size=self.patch_size)

        print(f"[FeatureExtractor] loading checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        if "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        elif "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        else:
            state_dict = ckpt

        # Detect checkpoint type and extract encoder weights
        new_state = {}
        
        # Check for BYOL checkpoint
        if any(k.startswith("online_encoder.net.model.") for k in state_dict.keys()):
            print("[FeatureExtractor] Detected BYOL checkpoint")
            prefix = "online_encoder.net.model."
            for k, v in state_dict.items():
                if k.startswith(prefix):
                    new_k = k[len(prefix):]
                    new_state[new_k] = v
                    
        # Check for Le-JEPA checkpoint
        elif any(k.startswith("backbone.") for k in state_dict.keys()):
            print("[FeatureExtractor] Detected Le-JEPA checkpoint")
            prefix = "backbone."
            for k, v in state_dict.items():
                if k.startswith(prefix):
                    new_k = k[len(prefix):]
                    new_state[new_k] = v
                    
        # Default to MoCo checkpoint
        else:
            print("[FeatureExtractor] Assuming MoCo checkpoint")
            # keep module.base_encoder.*, drop projection head
            for k, v in list(state_dict.items()):
                if k.startswith("module.base_encoder") and not k.startswith("module.base_encoder.head"):
                    new_k = k[len("module.base_encoder."):]
                    new_state[new_k] = v

        missing, unexpected = self.encoder.load_state_dict(new_state, strict=False)
        print("[FeatureExtractor] loaded into encoder.")
        print("  missing keys:", missing)
        print("  unexpected keys:", unexpected)

        self.encoder.to(self.device)
        self.encoder.eval()

        # ImageNet normalization
        self.preprocess = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

    def extract_batch_features(self, images):
        """batch of PIL images -> feature matrix (B, D)."""
        batch = torch.stack([self.preprocess(img) for img in images]).to(self.device)
        with torch.no_grad():
            if self.pooling_strategy > 0:
                feats = self.encoder.forward_intermediates(batch)
                cls_token = feats[:, 0]
                patches = feats[:, 1:]
                
                if self.pooling_strategy == 1:
                    # Avg pool
                    out = patches.mean(dim=1)
                elif self.pooling_strategy == 2:
                    # Top-k avg pool
                    patch_norms = torch.norm(patches, p=2, dim=-1) # [B, N]
                    k = min(self.top_k, patches.size(1))
                    _, top_indices = patch_norms.topk(k, dim=1) # [B, k]
                    top_indices_expanded = top_indices.unsqueeze(-1).expand(-1, -1, patches.size(-1))
                    top_patches = torch.gather(patches, 1, top_indices_expanded) # [B, k, D]
                    out = top_patches.mean(dim=1)
                elif self.pooling_strategy == 3:
                    # Top-k flatten
                    patch_norms = torch.norm(patches, p=2, dim=-1)
                    k = min(self.top_k, patches.size(1))
                    _, top_indices = patch_norms.topk(k, dim=1)
                    top_indices_expanded = top_indices.unsqueeze(-1).expand(-1, -1, patches.size(-1))
                    top_patches = torch.gather(patches, 1, top_indices_expanded)
                    out = top_patches.flatten(1)
                else:
                    raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")

                if self.concat_cls:
                    out = torch.cat([cls_token, out], dim=1)
                
                feats = out

            elif self.use_patch:
                feats = self.encoder.forward_intermediates(batch)
                feats = feats[:, 1:]
                feats = feats.flatten(1)
            elif hasattr(self.encoder, "forward_features"):
                feats = self.encoder.forward_features(batch)  # [B, D]
            else:
                feats = self.encoder(batch)
        return feats.cpu().numpy()


class ImageDataset(Dataset):
    """simple image dataset for linear probe."""

    def __init__(self, image_dir, image_list, labels=None, resolution=224):
        self.image_dir = Path(image_dir)
        self.image_list = image_list
        self.labels = labels
        self.resolution = resolution

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        img_name = self.image_list[idx]
        img_path = self.image_dir / img_name

        image = Image.open(img_path).convert("RGB")
        image = image.resize((self.resolution, self.resolution), Image.BILINEAR)

        if self.labels is not None:
            return image, self.labels[idx], img_name
        return image, img_name


def collate_fn(batch):
    # train/val batch: (image, label, filename)
    if len(batch[0]) == 3:
        images = [item[0] for item in batch]
        labels = [item[1] for item in batch]
        filenames = [item[2] for item in batch]
        return images, labels, filenames
    # test batch: (image, filename)
    images = [item[0] for item in batch]
    filenames = [item[1] for item in batch]
    return images, filenames


def extract_features_from_dataloader(feature_extractor, dataloader, split_name="train"):
    """run encoder over a dataloader and stack features."""
    all_features = []
    all_labels = []
    all_filenames = []

    print(f"\nextracting features from {split_name} set...")

    for batch in tqdm(dataloader, desc=f"{split_name} features"):
        if len(batch) == 3:  # train/val
            images, labels, filenames = batch
            all_labels.extend(labels)
        else:
            images, filenames = batch

        feats = feature_extractor.extract_batch_features(images)
        all_features.append(feats)
        all_filenames.extend(filenames)

    features = np.concatenate(all_features, axis=0)
    labels = all_labels if all_labels else None

    print(f"  extracted {features.shape[0]} features of dimension {features.shape[1]}")
    return features, labels, all_filenames


def train_linear_for_C(train_features, train_labels,
                       val_features, val_labels,
                       C=1.0, max_iter=10000,
                       use_sklearn=True, device="cuda"):
    """
    train multinomial logistic regression for a given C.
    returns (clf, scaler, train_acc, val_acc).
    """
    train_features = np.asarray(train_features)
    val_features = np.asarray(val_features)
    train_labels = np.asarray(train_labels)
    val_labels = np.asarray(val_labels)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_features)
    X_val = scaler.transform(val_features)

    if use_sklearn:
        clf = LogisticRegression(
            C=C,
            max_iter=max_iter,
            multi_class="multinomial",
            solver="lbfgs",
            n_jobs=-1,
        )
        clf.fit(X_train, train_labels)
    else:
        # Map C to weight_decay: weight_decay ~ 1/C
        weight_decay = 1.0 / C if C > 0 else 0.0
        input_dim = X_train.shape[1]
        num_classes = int(max(np.max(train_labels), np.max(val_labels))) + 1
        
        clf = TorchLinearClassifier(input_dim, num_classes, device=device)
        # Using a fixed learning rate for Adam, and max_iter as epochs
        clf.fit(X_train, train_labels, epochs=max_iter, lr=3e-4, weight_decay=weight_decay)

    train_acc = clf.score(X_train, train_labels)
    val_acc = clf.score(X_val, val_labels)

    return clf, scaler, train_acc, val_acc


def grid_search_linear(train_features, train_labels,
                       val_features, val_labels,
                       C_list, max_iter,
                       use_sklearn=True, device="cuda"):
    """grid search over C_list, pick best C by val accuracy."""
    best_val_acc = -1.0
    best_C = None
    best_clf = None
    best_scaler = None
    best_train_acc = None

    print(f"\ngrid search over C for linear probe (use_sklearn={use_sklearn}):")
    for C in C_list:
        clf, scaler, train_acc, val_acc = train_linear_for_C(
            train_features, train_labels,
            val_features, val_labels,
            C=C, max_iter=max_iter,
            use_sklearn=use_sklearn, device=device
        )
        print(
            f"  C={C:6.3f} | "
            f"train {train_acc:.4f} ({train_acc*100:.2f}%)"
            f" | val {val_acc:.4f} ({val_acc*100:.2f}%)"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_C = C
            best_clf = clf
            best_scaler = scaler
            best_train_acc = train_acc

    print("\nbest C on val:")
    print(f"  C = {best_C}")
    print(f"  train accuracy = {best_train_acc:.4f} ({best_train_acc*100:.2f}%)")
    print(f"  val accuracy   = {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")

    return best_C, best_clf, best_scaler, best_train_acc, best_val_acc


def create_submission_from_linear(test_features, test_filenames,
                                  clf, scaler, output_path):
    """run linear classifier on test and write a kaggle-style CSV."""
    X_test = scaler.transform(test_features)
    preds = clf.predict(X_test)

    submission_df = pd.DataFrame({
        "id": test_filenames,
        "class_id": preds,
    })
    submission_df.to_csv(output_path, index=False)

    print("\n" + "=" * 60)
    print(f"submission file created: {output_path}")
    print("=" * 60)
    print(f"total predictions: {len(submission_df)}")
    print("\nfirst 10 predictions:")
    print(submission_df.head(10))
    print("\nclass distribution in predictions:")
    print(submission_df["class_id"].value_counts().head(10))

    print("\nvalidating submission format...")
    assert list(submission_df.columns) == ["id", "class_id"], "invalid columns!"
    assert submission_df["class_id"].min() >= 0, "invalid class_id < 0"
    assert submission_df["class_id"].max() <= 199, "invalid class_id > 199"
    assert submission_df.isnull().sum().sum() == 0, "missing values found!"
    print("✓ submission format is valid!")


def main():
    parser = argparse.ArgumentParser(
        description="linear probe + submission with MoCo ViT"
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="root dir with train/val/test folders and CSVs "
             "(prepare_cub200_for_kaggle.py output)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="path to MoCo checkpoint, e.g. ../../moco-v3/checkpoint_0200.pth.tar",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="vit_base",
        choices=["vit_small", "vit_base", "vit_conv_small", "vit_conv_base"],
        help="ViT architecture used for MoCo pretraining",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=96,
        help="image resolution (should match pretraining, 96 for this setup)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="batch size for feature extraction",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="number of workers for dataloaders",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="device to use (cuda or cpu)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="submit",
        choices=["eval", "submit"],
        help=(
            "eval: report train/val accuracy only; "
            "submit: pick best C on train/val, retrain on train+val, "
            "then generate submission on test"
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default="submission_linear.csv",
        help="output CSV path (used only in --mode submit)",
    )
    parser.add_argument(
        "--C_list",
        type=str,
        nargs="+",
        default=["1.0"],
        help="candidate C values, e.g. --C_list 0.1 0.3 1.0 3.0 10.0",
    )
    parser.add_argument(
        "--linear_max_iter",
        type=int,
        default=1000,
        help="max iterations for LogisticRegression",
    )
    parser.add_argument(
        "--use_patch",
        action="store_true",
        help="use all patch features for linear classification",
    )
    parser.add_argument(
        "--use_sklearn",
        action="store_true",
        help="use sklearn LogisticRegression instead of torch nn.Linear",
    )
    parser.add_argument(
        "--pooling_strategy",
        type=int,
        default=0,
        help="0: default, 1: avg pool, 2: top-k avg pool, 3: top-k flatten",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=1,
        help="k for top-k pooling strategies",
    )
    parser.add_argument(
        "--concat_cls",
        action="store_true",
        help="concatenate CLS token with pooled features",
    )

    args = parser.parse_args()

    # Parse C_list to handle both space-separated and comma-separated values
    C_list_floats = []
    for item in args.C_list:
        for val in item.split(','):
            if val.strip():
                C_list_floats.append(float(val.strip()))
    args.C_list = C_list_floats

    # Update output filename if pooling strategy is used
    if args.pooling_strategy > 0:
        base_name = args.output.rsplit('.', 1)[0]
        ext = args.output.rsplit('.', 1)[1] if '.' in args.output else 'csv'
        
        strategy_str = f"_pool{args.pooling_strategy}"
        if args.pooling_strategy in [2, 3]:
            strategy_str += f"_k{args.top_k}"
        if args.concat_cls:
            strategy_str += "_cls"
            
        args.output = f"{base_name}{strategy_str}.{ext}"
        print(f"Output filename updated to: {args.output}")

    # device selection
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"using device: {device}")

    data_dir = Path(args.data_dir)

    # load CSVs
    print("\nloading dataset metadata...")
    train_df = pd.read_csv(data_dir / "train_labels.csv")
    val_df = pd.read_csv(data_dir / "val_labels.csv")
    test_df = pd.read_csv(data_dir / "test_images.csv")

    print(f"  train:  {len(train_df)} images")
    print(f"  val:    {len(val_df)} images")
    print(f"  test:   {len(test_df)} images")
    print(f"  classes: {train_df['class_id'].nunique()}")

    # datasets
    print(f"\ncreating datasets (resolution={args.resolution}px)...")
    train_dataset = ImageDataset(
        data_dir / "train",
        train_df["filename"].tolist(),
        train_df["class_id"].tolist(),
        resolution=args.resolution,
    )
    val_dataset = ImageDataset(
        data_dir / "val",
        val_df["filename"].tolist(),
        val_df["class_id"].tolist(),
        resolution=args.resolution,
    )
    test_dataset = ImageDataset(
        data_dir / "test",
        test_df["filename"].tolist(),
        labels=None,
        resolution=args.resolution,
    )

    # dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    # feature extractor (MoCo ViT encoder)
    feature_extractor = FeatureExtractor(
        checkpoint_path=args.checkpoint,
        arch=args.arch,
        device=device,
        img_size=args.resolution,
        use_patch=args.use_patch,
        pooling_strategy=args.pooling_strategy,
        top_k=args.top_k,
        concat_cls=args.concat_cls,
    )

    # feature extraction
    train_features, train_labels, _ = extract_features_from_dataloader(
        feature_extractor, train_loader, "train"
    )
    val_features, val_labels, _ = extract_features_from_dataloader(
        feature_extractor, val_loader, "val"
    )
    test_features, _, test_filenames = extract_features_from_dataloader(
        feature_extractor, test_loader, "test"
    )

    # grid search for best C
    best_C, best_clf, best_scaler, best_train_acc, best_val_acc = grid_search_linear(
        train_features, train_labels,
        val_features, val_labels,
        C_list=args.C_list,
        max_iter=args.linear_max_iter,
        use_sklearn=args.use_sklearn,
        device=device,
    )

    if args.mode == "eval":
        print("\n" + "=" * 60)
        print("done (eval mode). train/val evaluation only, no submission.")
        print("=" * 60)
        return

    # submit mode: retrain on train+val with best C, then create submission on test
    print("\nre-training linear classifier on train+val with best C =", best_C)
    X_tv = np.concatenate([train_features, val_features], axis=0)
    y_tv = np.concatenate([np.asarray(train_labels), np.asarray(val_labels)], axis=0)

    scaler = StandardScaler()
    X_tv_scaled = scaler.fit_transform(X_tv)

    if args.use_sklearn:
        final_clf = LogisticRegression(
            C=best_C,
            max_iter=args.linear_max_iter,
            multi_class="multinomial",
            solver="lbfgs",
            n_jobs=-1,
        )
        final_clf.fit(X_tv_scaled, y_tv)
    else:
        weight_decay = 1.0 / best_C if best_C > 0 else 0.0
        input_dim = X_tv_scaled.shape[1]
        num_classes = int(np.max(y_tv)) + 1
        final_clf = TorchLinearClassifier(input_dim, num_classes, device=device)
        final_clf.fit(X_tv_scaled, y_tv, epochs=args.linear_max_iter, lr=3e-4, weight_decay=weight_decay)

    # sanity check on train+val
    tv_acc = final_clf.score(X_tv_scaled, y_tv)
    print(f"\nfinal linear classifier on train+val:")
    print(f"  train+val accuracy: {tv_acc:.4f} ({tv_acc*100:.2f}%)")

    # predict on test and generate submission
    create_submission_from_linear(
        test_features, test_filenames,
        final_clf, scaler, args.output,
    )

    print("\n" + "=" * 60)
    print("done (submit mode). upload the generated CSV to kaggle.")
    print("=" * 60)


if __name__ == "__main__":
    main()
