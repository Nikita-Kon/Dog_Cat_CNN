import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
from main_model import CNN, CatDogDataset
import matplotlib.pyplot as plt
from pathlib import Path
import random
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import torch.nn as nn

def evaluate(model, loader, criterion, device='cpu'):
    model.eval()
    total_loss, correct, total = 0, 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

def evaluate_full(model, loader, class_names=['cat', 'dog'], device='cpu'):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            preds = model(images).argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

    # text report
    print(classification_report(all_labels, all_preds, target_names=class_names))

    # confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion matrix')
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    model = CNN()
    model.load_state_dict(torch.load(r'model/best.pth', map_location='cpu', weights_only=True))
    model.eval()
    criterion = nn.CrossEntropyLoss()

    ds = CatDogDataset(root=r'data/train', transform=transform)
    dataloader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    test_loss, test_acc = evaluate(model, dataloader, criterion)
    print(f'Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.2%}')

    evaluate_full(model, dataloader)