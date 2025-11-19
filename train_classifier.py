import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sn
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import numpy as np

# --- Import our custom files ---
from dataset import GestureDataset
from model import load_pretrained_model

# --- Configuration (Hyperparameters) ---
DATA_DIR = 'data/processed'
CLIP_LENGTH = 32
BATCH_SIZE = 8
EPOCHS = 20
LEARNING_RATE = 1e-4
MODEL_SAVE_PATH = 'models/classifier_baseline.pth'
REPORT_SAVE_DIR = 'reports'

# Create directories if they don't exist
os.makedirs('models', exist_ok=True)
os.makedirs(REPORT_SAVE_DIR, exist_ok=True)


# --- End Configuration ---

def train_one_epoch(model, loader, criterion, optimizer, device, epoch, writer):
    """
    Runs a single training epoch.

    :param model: The 3D-CNN model
    :param loader: The DataLoader for training data
    :param criterion: The loss function (e.t., CrossEntropyLoss)
    :param optimizer: The optimizer (e.g., Adam)
    :param device: 'cuda' or 'cpu'
    :param epoch: The current epoch number (for logging)
    :param writer: The TensorBoard SummaryWriter
    :return: The average training loss for this epoch
    """
    model.train()  # Set model to training mode (enables dropout, etc.)
    total_loss = 0.0

    # Use tqdm for a live progress bar
    progress_bar = tqdm(loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [Train]", unit="batch")

    for i, (clips, labels) in enumerate(progress_bar):
        # 1. Move data to the GPU
        clips, labels = clips.to(device), labels.to(device)

        # 2. Clear old gradients
        optimizer.zero_grad()

        # 3. Forward Pass: Get model predictions
        outputs = model(clips)

        # 4. Calculate Loss
        loss = criterion(outputs, labels)

        # 5. Backward Pass: Calculate gradients
        loss.backward()

        # 6. Optimizer Step: Update model weights
        optimizer.step()

        # 7. Logging
        total_loss += loss.item()
        progress_bar.set_postfix(loss=total_loss / (i + 1))  # Update progress bar

    avg_loss = total_loss / len(loader)

    # Log to TensorBoard
    writer.add_scalar('Loss/train', avg_loss, epoch)

    return avg_loss


def validate(model, loader, criterion, device, epoch, writer, class_names):
    """
    Runs a single validation epoch.

    :return: Tuple of (avg_loss, accuracy, all_labels, all_preds)
    """
    model.eval()  # Set model to evaluation mode (disables dropout)
    total_loss = 0.0
    all_labels = []
    all_preds = []

    # Disable gradient calculations during validation
    with torch.no_grad():
        progress_bar = tqdm(loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [Val]", unit="batch")

        for i, (clips, labels) in enumerate(progress_bar):
            # 1. Move data to GPU
            clips, labels = clips.to(device), labels.to(device)

            # 2. Forward Pass
            outputs = model(clips)

            # 3. Calculate Loss
            loss = criterion(outputs, labels)

            # 4. Get Predictions
            # torch.max returns (values, indices)
            _, predicted = torch.max(outputs.data, 1)

            # 5. Store labels and predictions for final report
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

            # 6. Logging
            total_loss += loss.item()
            progress_bar.set_postfix(loss=total_loss / (i + 1))

    avg_loss = total_loss / len(loader)
    accuracy = accuracy_score(all_labels, all_preds)

    # Log to TensorBoard
    writer.add_scalar('Loss/val', avg_loss, epoch)
    writer.add_scalar('Accuracy/val', accuracy, epoch)

    return avg_loss, accuracy, all_labels, all_preds


def save_plots(train_losses, val_losses, val_accuracies):
    """Saves plots for loss and accuracy."""

    # Loss Plot
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    plt.savefig(os.path.join(REPORT_SAVE_DIR, 'loss_plot.png'))
    plt.close()

    # Accuracy Plot
    plt.figure(figsize=(10, 5))
    plt.plot(val_accuracies, label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.title('Validation Accuracy')
    plt.savefig(os.path.join(REPORT_SAVE_DIR, 'accuracy_plot.png'))
    plt.close()


def save_reports(labels, preds, class_names):
    """Saves the classification report and confusion matrix."""

    # 1. Classification Report (Text)
    report_str = classification_report(labels, preds, target_names=class_names, zero_division=0)
    report_path = os.path.join(REPORT_SAVE_DIR, 'classification_report.txt')
    with open(report_path, 'w') as f:
        f.write(report_str)

    # 2. Confusion Matrix (Image)
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(15, 12))
    sn.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(REPORT_SAVE_DIR, 'confusion_matrix.png'))
    plt.close()


def main():
    """
    The main function to orchestrate the entire training process.
    """

    # --- 1. Setup ---
    print("--- 1. Setup ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- 2. DataLoaders ---
    print("\n--- 2. Loading Data ---")
    train_dataset = GestureDataset(
        data_dir=os.path.join(DATA_DIR, 'train'),
        clip_length=CLIP_LENGTH,
        split='train'
    )
    val_dataset = GestureDataset(
        data_dir=os.path.join(DATA_DIR, 'test'),
        clip_length=CLIP_LENGTH,
        split='val'
    )

    class_names = train_dataset.classes
    num_classes = len(class_names)
    print(f"Found {num_classes} classes: {class_names}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,  # Shuffle training data
        num_workers=4  # Use 4 parallel workers to load data
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,  # No need to shuffle validation data
        num_workers=4
    )

    # --- 3. Model, Criterion, Optimizer ---
    print("\n--- 3. Initializing Model ---")
    model = load_pretrained_model(num_classes=num_classes).to(device)

    # Loss Function
    criterion = nn.CrossEntropyLoss()

    # Optimizer (Adam is a good default)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- 4. TensorBoard ---
    print("\n--- 4. Setting up TensorBoard ---")
    # Logs will be saved in 'runs/classifier_baseline'
    writer = SummaryWriter(f'runs/classifier_baseline')
    print(f"Run 'tensorboard --logdir=runs' in your terminal to view live graphs.")

    # --- 5. Training Loop ---
    print("\n--- 5. Starting Training Loop ---")
    best_val_accuracy = 0.0

    # Lists to store metrics for final plots
    all_train_losses = []
    all_val_losses = []
    all_val_accuracies = []

    for epoch in range(EPOCHS):
        # Train one epoch
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, writer
        )

        # Validate one epoch
        val_loss, val_accuracy, _, _ = validate(
            model, val_loader, criterion, device, epoch, writer, class_names
        )

        # Store metrics
        all_train_losses.append(train_loss)
        all_val_losses.append(val_loss)
        all_val_accuracies.append(val_accuracy)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} -> Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}")

        # Save the "best" model
        # This saves the model weights every time we get a new
        # highest validation accuracy
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            print(f"  New best accuracy! Saving model to {MODEL_SAVE_PATH}")
            torch.save(model.state_dict(), MODEL_SAVE_PATH)

    writer.close()

    # --- 6. Final Evaluation & Reporting ---
    print("\n--- 6. Training Complete. Generating final reports... ---")

    # Load the best model weights that we saved
    model.load_state_dict(torch.load(MODEL_SAVE_PATH))

    # Run validation one last time on the *best* model to get final preds
    _, _, final_labels, final_preds = validate(
        model, val_loader, criterion, device, EPOCHS,  # Use EPOCHS just for logging
        SummaryWriter(),  # A dummy writer, as we're done logging
        class_names
    )

    # Save all the plots and reports
    save_plots(all_train_losses, all_val_losses, all_val_accuracies)
    save_reports(final_labels, final_preds, class_names)

    print(f"\nAll done! Your trained model is saved at:")
    print(f"{MODEL_SAVE_PATH}")
    print(f"Your reports and plots are saved in:")
    print(f"{REPORT_SAVE_DIR}")


if __name__ == '__main__':
    main()