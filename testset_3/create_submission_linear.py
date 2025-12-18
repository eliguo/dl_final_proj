"""
python create_submission_linear.py \
  --data_dir ./data \
  --checkpoint ../../moco-v3/checkpoint_0299.pth.tar \
  --arch vit_base \
  --resolution 96 \
  --batch_size 64 \
  --num_workers 4 \
  --C_list 0.03,0.1,0.3,1.0,3.0,10.0 \
  --max_iter 1000 \
  --output submission.csv \
  --device cuda
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

THIS_DIR = Path(__file__).resolve().parent
MOCO_ROOT = THIS_DIR.parent.parent / "moco-v3"
sys.path.append(str(MOCO_ROOT))

import vits


class FeatureExtractor:
    """MoCo ViT encoder wrapper that returns CLS embeddings."""

    def __init__(self, checkpoint_path, arch="vit_base", device="cuda", img_size=96):
        self.device = device
        self.arch = arch
        self.img_size = img_size

        print(f"[FeatureExtractor] building encoder arch={arch}, img_size={img_size} ...")
        self.encoder = vits.__dict__[arch]()

        print(f"[FeatureExtractor] loading MoCo checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)

        # keep module.base_encoder.*, drop projection head
        new_state = {}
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

        # imagenet normalization
        self.preprocess = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

    def extract_batch_features(self, images):
        """batch of PIL images -> (B, D) numpy array."""
        batch = torch.stack([self.preprocess(img) for img in images]).to(self.device)
        with torch.no_grad():
            if hasattr(self.encoder, "forward_features"):
                feats = self.encoder.forward_features(batch)  # [B, D]
            else:
                feats = self.encoder(batch)
        return feats.cpu().numpy()


class ImageDataset(Dataset):
    """simple image dataset for sun397."""

    def __init__(self, image_dir, image_list, labels=None, resolution=96):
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
    # train/val: (image, label, filename)
    if len(batch[0]) == 3:
        images = [b[0] for b in batch]
        labels = [b[1] for b in batch]
        filenames = [b[2] for b in batch]
        return images, labels, filenames
    # test: (image, filename)
    images = [b[0] for b in batch]
    filenames = [b[1] for b in batch]
    return images, filenames


def extract_features_from_dataloader(feature_extractor, dataloader, split_name="train"):
    """run encoder over a dataloader and stack features."""
    all_features = []
    all_labels = []
    all_filenames = []

    print(f"\nextracting features from {split_name} set...")

    for batch in tqdm(dataloader, desc=f"{split_name} features"):
        if len(batch) == 3:
            images, labels, filenames = batch
            all_labels.extend(labels)
        else:
            images, filenames = batch

        feats = feature_extractor.extract_batch_features(images)
        all_features.append(feats)
        all_filenames.extend(filenames)

    features = np.concatenate(all_features, axis=0)
    labels = all_labels if len(all_labels) > 0 else None

    print(f"  extracted {features.shape[0]} features of dimension {features.shape[1]}")
    return features, labels, all_filenames


def run_linear_probe(
    X_train, y_train,
    X_val, y_val,
    C_list,
    max_iter=1000,
    random_state=0,
):
    """
    run linear probe over a list of C values.
    returns:
      - results: [(C, train_acc, val_acc), ...]
      - best_C: argmax on val accuracy
    """
    results = []

    for C in C_list:
        print(f"\n=== training linear classifier: C={C} ===")
        clf = LogisticRegression(
            C=C,
            max_iter=max_iter,
            multi_class="multinomial",
            solver="lbfgs",
            random_state=random_state,
        )
        clf.fit(X_train, y_train)

        train_acc = clf.score(X_train, y_train)
        val_acc = clf.score(X_val, y_val)

        print("linear probe results:")
        print(f"  train accuracy: {train_acc:.4f} ({train_acc * 100:.2f}%)")
        print(f"  val accuracy:   {val_acc:.4f} ({val_acc * 100:.2f}%)")

        if hasattr(clf, "n_iter_"):
            n_iter = np.max(clf.n_iter_)
            if n_iter >= max_iter:
                print(f"  [warning] reached max_iter={max_iter}, "
                      f"may not have fully converged (n_iter={n_iter}).")

        results.append((C, train_acc, val_acc))

    print("\n=== summary over C values ===")
    for C, tr, va in results:
        print(f"  C={C:7g}  train={tr * 100:6.2f}%  val={va * 100:6.2f}%")

    best_C, best_train, best_val = max(results, key=lambda x: x[2])
    print(f"\nbest C by val accuracy: C={best_C}  "
          f"(val={best_val * 100:.2f}%, train={best_train * 100:.2f}%)")

    return results, best_C


def create_submission(test_features, test_filenames, classifier, output_path, num_classes):
    """run final linear model on test set and write submission CSV."""
    print("\ngenerating predictions on test set (final linear model)...")
    preds = classifier.predict(test_features)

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
    print("\nclass distribution in predictions (top 10 classes):")
    print(submission_df["class_id"].value_counts().head(10))

    # simple sanity checks (upper bound from num_classes)
    print("\nvalidating submission format...")
    assert list(submission_df.columns) == ["id", "class_id"], "invalid columns!"
    assert submission_df["class_id"].min() >= 0, "invalid class_id < 0"
    assert submission_df["class_id"].max() < num_classes, f"invalid class_id > {num_classes - 1}"
    assert submission_df.isnull().sum().sum() == 0, "missing values found!"
    print("✓ submission format is valid!")


def main():
    parser = argparse.ArgumentParser(
        description="optimized linear probe (MoCo ViT on sun397)"
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="output dir from prepare_sun397_for_kaggle.py "
             "(contains train/val/test and CSVs)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="path to MoCo checkpoint, e.g. ../../moco-v3/checkpoint_0199.pth.tar",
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
        help="image resize resolution (should match pretraining, default 96)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="batch size for feature extraction (sun397 is large, may need smaller)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="num_workers for dataloaders",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="cuda or cpu",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="submission_sun397_linear.csv",
        help="path to final submission CSV",
    )

    parser.add_argument(
        "--C_list",
        type=str,
        default="0.01,0.03,0.1,0.3",
        help="comma-separated list of C values, e.g. '0.01,0.03,0.1'",
    )
    parser.add_argument(
        "--max_iter",
        type=int,
        default=1000,
        help="max iterations for LogisticRegression",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=0,
        help="random_state for LogisticRegression",
    )
    parser.add_argument(
        "--no_submission",
        action="true",
        help="only report train/val metrics, do not write submission CSV",
    )

    args = parser.parse_args()

    # parse C_list
    C_list = [float(x) for x in args.C_list.split(",") if x.strip() != ""]
    print(f"candidates for C: {C_list}")

    # device
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"using device: {device}")

    data_dir = Path(args.data_dir)

    # read CSVs
    print("\nloading dataset metadata...")
    train_df = pd.read_csv(data_dir / "train_labels.csv")
    val_df = pd.read_csv(data_dir / "val_labels.csv")
    test_df = pd.read_csv(data_dir / "test_images.csv")

    print(f"  train:  {len(train_df)} images")
    print(f"  val:    {len(val_df)} images")
    print(f"  test:   {len(test_df)} images")
    num_classes = train_df["class_id"].nunique()
    print(f"  classes: {num_classes}")

    # optional: print a few scene names if class_mapping.csv exists
    class_mapping_path = data_dir / "class_mapping.csv"
    if class_mapping_path.exists():
        class_map = pd.read_csv(class_mapping_path)
        print("\nsample scene classes from class_mapping.csv:")
        print(class_map.head(10))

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

    # feature extractor
    feature_extractor = FeatureExtractor(
        checkpoint_path=args.checkpoint,
        arch=args.arch,
        device=device,
        img_size=args.resolution,
    )

    # extract features
    X_train, y_train, _ = extract_features_from_dataloader(
        feature_extractor, train_loader, split_name="train"
    )
    X_val, y_val, _ = extract_features_from_dataloader(
        feature_extractor, val_loader, split_name="val"
    )
    X_test, _, test_filenames = extract_features_from_dataloader(
        feature_extractor, test_loader, split_name="test"
    )

    y_train = np.array(y_train, dtype=np.int64)
    y_val = np.array(y_val, dtype=np.int64)

    # standardize features (fit on train)
    print("\nstandardizing features (fit on train, apply to val/test)...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # linear probe over C_list
    results, best_C = run_linear_probe(
        X_train_scaled, y_train,
        X_val_scaled, y_val,
        C_list=C_list,
        max_iter=args.max_iter,
        random_state=args.random_state,
    )

    if args.no_submission:
        print("\nno submission generated because --no_submission is set.")
        return

    # train final model on train+val
    print(f"\n=== training final linear model on train+val with C={best_C} ===")
    X_trainval_scaled = np.concatenate([X_train_scaled, X_val_scaled], axis=0)
    y_trainval = np.concatenate([y_train, y_val], axis=0)

    final_clf = LogisticRegression(
        C=best_C,
        max_iter=args.max_iter,
        multi_class="multinomial",
        solver="lbfgs",
        random_state=args.random_state,
    )
    final_clf.fit(X_trainval_scaled, y_trainval)

    trainval_acc = final_clf.score(X_trainval_scaled, y_trainval)
    print(f"final linear model (train+val) accuracy: "
          f"{trainval_acc:.4f} ({trainval_acc * 100:.2f}%)")

    # predict on test and write submission
    create_submission(
        X_test_scaled,
        test_filenames,
        final_clf,
        args.output,
        num_classes=num_classes,
    )

    print("\n" + "=" * 60)
    print("done (linear probe on sun397). submission file is ready for kaggle.")
    print("=" * 60)


if __name__ == "__main__":
    main()
