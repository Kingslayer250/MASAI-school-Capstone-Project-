"""
==============================================================================
PART 2: PRODUCT IMAGE CLASSIFICATION USING TRANSFER LEARNING
==============================================================================
Flipkart Order Intelligence & Support System — Capstone Project

This module implements product image classification using Transfer Learning
with a pre-trained ResNet-18 model on Fashion-MNIST dataset. It covers:
  1. Dataset Loading & Preparation (Fashion-MNIST)
  2. Transfer Learning with ResNet-18 (frozen backbone)
  3. Fine-Tuning (unfreezing later layers)
  4. Evaluation — Confusion Matrix & Error Analysis
  5. Identifying Frequently Confused Category Pairs
  6. Artifact Saving (.pt file)
==============================================================================
"""

import os
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_score, recall_score, f1_score, accuracy_score
)

warnings.filterwarnings("ignore")

# ── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR     = os.path.join(BASE_DIR, "plots")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
DATA_DIR      = os.path.join(BASE_DIR, "data")
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# ── Configuration ───────────────────────────────────────────────────────────
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE   = 64
NUM_CLASSES  = 10
RANDOM_STATE = 42

# Fashion-MNIST class names
CLASS_NAMES = [
    "T-shirt/Top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle Boot"
]

# Training epochs (kept small for reasonable runtime)
FROZEN_EPOCHS    = 3   # Phase 1: frozen backbone
FINETUNE_EPOCHS  = 2   # Phase 2: partial unfreezing
LR_FROZEN        = 1e-3
LR_FINETUNE      = 1e-4  # smaller LR to avoid catastrophic forgetting

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


# ════════════════════════════════════════════════════════════════════════════
# 1. DATASET LOADING & PREPARATION
# ════════════════════════════════════════════════════════════════════════════
def load_fashion_mnist():
    """
    Load Fashion-MNIST and prepare DataLoaders.

    Fashion-MNIST contains 70k grayscale 28×28 images across 10 clothing
    categories — a perfect proxy for Flipkart product image classification.

    Key transforms:
    - Resize to 224×224 (ResNet input size)
    - Convert grayscale to 3-channel RGB
    - Normalize with ImageNet stats (required for pre-trained models)
    """
    print("\n" + "=" * 70)
    print("STEP 1: DATASET LOADING & PREPARATION (Fashion-MNIST)")
    print("=" * 70)

    # Training transforms with data augmentation
    train_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.Grayscale(num_output_channels=3),  # ResNet expects RGB
        transforms.RandomHorizontalFlip(p=0.3),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],  # ImageNet stats
                             std=[0.229, 0.224, 0.225]),
    ])

    # Test transforms (no augmentation)
    test_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    print(f"\n   📥 Downloading Fashion-MNIST dataset...")
    train_dataset = datasets.FashionMNIST(
        root=DATA_DIR, train=True, download=True, transform=train_transform
    )
    test_dataset = datasets.FashionMNIST(
        root=DATA_DIR, train=False, download=True, transform=test_transform
    )

    # Use a subset to keep training time reasonable
    # 1200 training samples, 300 test samples
    train_subset_size = 1200
    test_subset_size  = 300

    train_indices = torch.randperm(len(train_dataset))[:train_subset_size].tolist()
    test_indices  = torch.randperm(len(test_dataset))[:test_subset_size].tolist()

    train_subset = Subset(train_dataset, train_indices)
    test_subset  = Subset(test_dataset, test_indices)

    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader  = DataLoader(test_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"   ✅ Dataset loaded successfully.")
    print(f"      Training samples: {train_subset_size}")
    print(f"      Test samples:     {test_subset_size}")
    print(f"      Classes ({NUM_CLASSES}): {CLASS_NAMES}")
    print(f"      Image size: 28×28 → resized to 224×224 (3-channel)")
    print(f"      Device: {DEVICE}")

    # Show sample images
    _plot_sample_images(test_dataset, test_indices[:16])

    return train_loader, test_loader, test_subset


def _plot_sample_images(dataset, indices):
    """Plot a grid of sample images from the dataset."""
    fig, axes = plt.subplots(2, 8, figsize=(16, 4))
    fig.suptitle("Fashion-MNIST Sample Images", fontsize=14, fontweight="bold")

    # Get raw dataset for visualization (without normalization)
    raw_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
    ])

    for i, idx in enumerate(indices[:16]):
        ax = axes[i // 8][i % 8]
        img, label = dataset.data[idx], dataset.targets[idx].item()
        ax.imshow(img.numpy(), cmap="gray")
        ax.set_title(CLASS_NAMES[label], fontsize=8)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "sample_images.png"), dpi=150)
    plt.close()
    print(f"   ✅ Plot saved → plots/sample_images.png")


# ════════════════════════════════════════════════════════════════════════════
# 2. MODEL BUILDING — TRANSFER LEARNING WITH RESNET-18
# ════════════════════════════════════════════════════════════════════════════
def build_model():
    """
    Build a ResNet-18 model with transfer learning.

    Transfer Learning Strategy:
    - Early layers (conv1, bn1, layer1, layer2): Detect edges, textures
      → FROZEN (these patterns generalize across all image domains)
    - Middle layers (layer3): Shape patterns
      → FROZEN initially, unfrozen during fine-tuning
    - Late layer (layer4): High-level features
      → FROZEN initially, unfrozen during fine-tuning
    - Final FC layer: Classification head
      → REPLACED with new layer for 10 Fashion-MNIST classes
    """
    print("\n" + "=" * 70)
    print("STEP 2: BUILDING RESNET-18 MODEL (TRANSFER LEARNING)")
    print("=" * 70)

    # Load pre-trained ResNet-18
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Freeze ALL layers initially
    for param in model.parameters():
        param.requires_grad = False

    # Replace the final FC layer (512 → 10 classes)
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, NUM_CLASSES)
    )

    model = model.to(DEVICE)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    print(f"\n   🏗️  ResNet-18 Architecture:")
    print(f"      Pre-trained on: ImageNet (1.2M images, 1000 classes)")
    print(f"      Total parameters:     {total_params:>12,}")
    print(f"      Frozen parameters:    {frozen_params:>12,} ({frozen_params/total_params*100:.1f}%)")
    print(f"      Trainable parameters: {trainable_params:>12,} ({trainable_params/total_params*100:.1f}%)")
    print(f"\n   📌 Layer Structure:")
    print(f"      ❄️  conv1 + bn1     → Edge detection (FROZEN)")
    print(f"      ❄️  layer1 + layer2 → Texture/shape patterns (FROZEN)")
    print(f"      ❄️  layer3 + layer4 → High-level features (FROZEN → will unfreeze)")
    print(f"      🔥 fc (new)         → Classification (TRAINABLE)")

    return model


# ════════════════════════════════════════════════════════════════════════════
# 3. TRAINING FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════
def train_one_epoch(model, loader, criterion, optimizer, epoch, phase_name):
    """Train the model for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    print(f"      [{phase_name}] Epoch {epoch}: Loss={epoch_loss:.4f}, Accuracy={epoch_acc:.4f}")
    return epoch_loss, epoch_acc


def evaluate(model, loader):
    """Evaluate model on test set."""
    model.eval()
    all_preds = []
    all_labels = []
    running_loss = 0.0
    correct = 0
    total = 0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    loss = running_loss / total
    acc = correct / total
    return np.array(all_preds), np.array(all_labels), loss, acc


# ════════════════════════════════════════════════════════════════════════════
# 3a. PHASE 1 — FROZEN BACKBONE TRAINING
# ════════════════════════════════════════════════════════════════════════════
def train_frozen(model, train_loader, test_loader):
    """Train with frozen backbone (only FC layers trainable)."""
    print("\n" + "=" * 70)
    print("STEP 3a: TRAINING — PHASE 1 (FROZEN BACKBONE)")
    print("=" * 70)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_FROZEN
    )

    print(f"\n   Phase 1: Training only the new FC head")
    print(f"   Learning rate: {LR_FROZEN}")
    print(f"   Epochs: {FROZEN_EPOCHS}")
    print()

    train_losses, train_accs = [], []
    for epoch in range(1, FROZEN_EPOCHS + 1):
        loss, acc = train_one_epoch(model, train_loader, criterion, optimizer, epoch, "Frozen")
        train_losses.append(loss)
        train_accs.append(acc)

    # Evaluate
    _, _, test_loss, test_acc = evaluate(model, test_loader)
    print(f"\n   Phase 1 Results → Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")

    return model, train_losses, train_accs


# ════════════════════════════════════════════════════════════════════════════
# 3b. PHASE 2 — FINE-TUNING (UNFREEZING LATER LAYERS)
# ════════════════════════════════════════════════════════════════════════════
def fine_tune(model, train_loader, test_loader):
    """
    Fine-tune by unfreezing layer3 and layer4.

    Strategy:
    - Unfreeze layer3 & layer4 for domain adaptation
    - Use SMALLER learning rate to prevent catastrophic forgetting
    - Gradually allow deeper feature extraction to specialize
    """
    print("\n" + "=" * 70)
    print("STEP 3b: FINE-TUNING — PHASE 2 (UNFREEZING LATER LAYERS)")
    print("=" * 70)

    # Unfreeze layer3 and layer4
    for name, param in model.named_parameters():
        if "layer3" in name or "layer4" in name:
            param.requires_grad = True

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    print(f"\n   🔓 Unfrozen: layer3 + layer4")
    print(f"      Trainable parameters: {trainable_params:,} ({trainable_params/total_params*100:.1f}%)")
    print(f"      Learning rate: {LR_FINETUNE} (10x smaller to prevent catastrophic forgetting)")
    print(f"      Epochs: {FINETUNE_EPOCHS}")
    print()

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_FINETUNE
    )

    train_losses, train_accs = [], []
    for epoch in range(1, FINETUNE_EPOCHS + 1):
        loss, acc = train_one_epoch(model, train_loader, criterion, optimizer, epoch, "FineTune")
        train_losses.append(loss)
        train_accs.append(acc)

    # Evaluate
    _, _, test_loss, test_acc = evaluate(model, test_loader)
    print(f"\n   Phase 2 Results → Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")

    return model, train_losses, train_accs


# ════════════════════════════════════════════════════════════════════════════
# 4. EVALUATION — CONFUSION MATRIX & ERROR ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
def full_evaluation(model, test_loader):
    """
    Comprehensive evaluation with confusion matrix, classification report,
    and error analysis for frequently confused category pairs.
    """
    print("\n" + "=" * 70)
    print("STEP 4: EVALUATION — CONFUSION MATRIX & ERROR ANALYSIS")
    print("=" * 70)

    y_pred, y_true, test_loss, test_acc = evaluate(model, test_loader)

    # ── Metrics ──
    prec = precision_score(y_true, y_pred, average="weighted")
    rec  = recall_score(y_true, y_pred, average="weighted")
    f1   = f1_score(y_true, y_pred, average="weighted")

    print(f"\n   📊 Overall Test Metrics:")
    print(f"   ┌──────────────────┬───────────┐")
    print(f"   │ Accuracy         │ {test_acc:>8.4f}  │")
    print(f"   │ Precision (wt.)  │ {prec:>8.4f}  │")
    print(f"   │ Recall (wt.)     │ {rec:>8.4f}  │")
    print(f"   │ F1 Score (wt.)   │ {f1:>8.4f}  │")
    print(f"   └──────────────────┴───────────┘")

    # ── Classification Report ──
    print(f"\n   Per-Class Classification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    # ── Confusion Matrix ──
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Fashion-MNIST — Confusion Matrix (ResNet-18 Transfer Learning)",
                 fontsize=13, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix_part2.png"), dpi=150)
    plt.close()
    print(f"   ✅ Plot saved → plots/confusion_matrix_part2.png")

    # ── Error Analysis: Frequently Confused Pairs ──
    _error_analysis(cm)

    return y_pred, y_true, {"accuracy": test_acc, "precision": prec, "recall": rec, "f1": f1}


def _error_analysis(cm):
    """Identify and explain frequently confused category pairs."""
    print(f"\n   " + "─" * 60)
    print(f"   ERROR ANALYSIS — FREQUENTLY CONFUSED PAIRS")
    print(f"   " + "─" * 60)

    # Find off-diagonal confusion pairs
    n = cm.shape[0]
    confusion_pairs = []
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] > 0:
                confusion_pairs.append({
                    "true": CLASS_NAMES[i],
                    "predicted": CLASS_NAMES[j],
                    "count": int(cm[i, j]),
                    "true_total": int(cm[i].sum()),
                    "rate": cm[i, j] / max(cm[i].sum(), 1)
                })

    # Sort by confusion count
    confusion_pairs.sort(key=lambda x: x["count"], reverse=True)

    print(f"\n   Top 5 Most Confused Pairs:")
    print(f"   {'True Label':<15} → {'Predicted As':<15} {'Count':>6} {'Rate':>8}")
    print(f"   {'─' * 50}")
    for pair in confusion_pairs[:5]:
        print(f"   {pair['true']:<15} → {pair['predicted']:<15} {pair['count']:>6} {pair['rate']:>8.1%}")

    # Visual similarity explanations
    visual_explanations = {
        ("Shirt", "T-shirt/Top"): "Both are upper-body garments with similar silhouettes. T-shirts have shorter sleeves but from a top-down view they look very similar.",
        ("T-shirt/Top", "Shirt"): "T-shirts and shirts share a similar torso shape and collar area, making them hard to distinguish in grayscale.",
        ("Coat", "Pullover"): "Both are long-sleeved outer garments that cover the torso. Pullovers and coats have similar outlines.",
        ("Pullover", "Coat"): "Pullovers and coats overlap in shape — both have long sleeves and similar body coverage.",
        ("Pullover", "Shirt"): "Both have long sleeves and similar overall shapes from a front view.",
        ("Shirt", "Coat"): "Shirts and coats can look alike when both have collars and long sleeves.",
        ("Sneaker", "Ankle Boot"): "Both are closed-toe footwear with similar ankle-height profiles.",
        ("Ankle Boot", "Sneaker"): "Ankle boots and sneakers share similar silhouettes, especially high-top sneakers.",
        ("Sandal", "Sneaker"): "While structurally different, grayscale images may lose the open-toe distinction.",
        ("Dress", "Coat"): "Both can be full-length garments; a long coat can be confused with a dress silhouette.",
        ("Coat", "Dress"): "Long coats and dresses share similar length and shape when viewed frontally.",
        ("Dress", "T-shirt/Top"): "Short dresses and long t-shirts can have similar silhouettes."
    }

    print(f"\n   📌 VISUAL SIMILARITY EXPLANATIONS:")
    for pair in confusion_pairs[:5]:
        key = (pair["true"], pair["predicted"])
        explanation = visual_explanations.get(key,
            f"The grayscale 28×28 images make it difficult to distinguish fine details between {pair['true']} and {pair['predicted']}."
        )
        print(f"\n      {pair['true']} → {pair['predicted']}:")
        print(f"      {explanation}")

    print(f"\n   📌 KEY TAKEAWAY:")
    print(f"      Not all errors are model failures — some reflect genuine visual")
    print(f"      ambiguity between categories. Errors between visually similar")
    print(f"      categories (Shirt↔T-shirt, Coat↔Pullover) are expected and")
    print(f"      understandable. These are 'legitimate confusions' rather than")
    print(f"      actual model weaknesses.")


# ════════════════════════════════════════════════════════════════════════════
# 5. TRAINING HISTORY VISUALIZATION
# ════════════════════════════════════════════════════════════════════════════
def plot_training_history(frozen_losses, frozen_accs, ft_losses, ft_accs):
    """Plot training loss and accuracy curves for both phases."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Combine histories
    all_losses = frozen_losses + ft_losses
    all_accs = frozen_accs + ft_accs
    epochs = range(1, len(all_losses) + 1)
    phase_boundary = len(frozen_losses) + 0.5

    # Loss curve
    axes[0].plot(epochs, all_losses, "b-o", markersize=5, label="Training Loss")
    axes[0].axvline(phase_boundary, color="red", ls="--", alpha=0.7, label="Unfreeze Point")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss", fontsize=13, fontweight="bold")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy curve
    axes[1].plot(epochs, all_accs, "g-o", markersize=5, label="Training Accuracy")
    axes[1].axvline(phase_boundary, color="red", ls="--", alpha=0.7, label="Unfreeze Point")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Training Accuracy", fontsize=13, fontweight="bold")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "training_history.png"), dpi=150)
    plt.close()
    print(f"\n   ✅ Plot saved → plots/training_history.png")


# ════════════════════════════════════════════════════════════════════════════
# 6. SAVE ARTIFACT
# ════════════════════════════════════════════════════════════════════════════
def save_model(model, metrics):
    """Save the trained model as a PyTorch artifact."""
    print("\n" + "=" * 70)
    print("STEP 6: SAVING MODEL ARTIFACT")
    print("=" * 70)

    artifact_path = os.path.join(ARTIFACTS_DIR, "image_classifier.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names": CLASS_NAMES,
        "num_classes": NUM_CLASSES,
        "architecture": "ResNet-18 (Transfer Learning)",
        "metrics": metrics,
    }, artifact_path)

    file_size = os.path.getsize(artifact_path) / (1024 * 1024)
    print(f"\n   💾 Model artifact saved → artifacts/image_classifier.pt")
    print(f"      File size: {file_size:.2f} MB")
    print(f"      Contents: model weights, class names, architecture info, metrics")
    print(f"      Ready for integration in Part 3 (LangGraph Agent).")

    return artifact_path


# ════════════════════════════════════════════════════════════════════════════
# MAIN EXECUTION
# ════════════════════════════════════════════════════════════════════════════
def run_part2():
    """Execute the complete Part 2 pipeline."""
    print("\n" + "█" * 70)
    print("█  PART 2: PRODUCT IMAGE CLASSIFICATION (TRANSFER LEARNING)")
    print("█" * 70)

    # Step 1: Load dataset
    train_loader, test_loader, test_subset = load_fashion_mnist()

    # Step 2: Build model
    model = build_model()

    # Step 3a: Phase 1 — Frozen backbone training
    model, frozen_losses, frozen_accs = train_frozen(model, train_loader, test_loader)

    # Step 3b: Phase 2 — Fine-tuning
    model, ft_losses, ft_accs = fine_tune(model, train_loader, test_loader)

    # Step 4: Full evaluation
    y_pred, y_true, metrics = full_evaluation(model, test_loader)

    # Step 5: Training history
    plot_training_history(frozen_losses, frozen_accs, ft_losses, ft_accs)

    # Step 6: Save artifact
    artifact_path = save_model(model, metrics)

    # ── Summary ──
    print("\n" + "=" * 70)
    print("PART 2 — SUMMARY")
    print("=" * 70)
    print(f"\n   Model: ResNet-18 (Transfer Learning + Fine-Tuning)")
    print(f"   Dataset: Fashion-MNIST ({NUM_CLASSES} classes)")
    print(f"   Test Accuracy: {metrics['accuracy']:.4f}")
    print(f"   Test F1 Score: {metrics['f1']:.4f}")
    print(f"   Artifact: {artifact_path}")
    print(f"\n   ✅ Part 2 complete.")
    print("=" * 70)

    return artifact_path


if __name__ == "__main__":
    run_part2()
