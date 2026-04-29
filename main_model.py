import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.utils.data import Dataset, random_split
from PIL import Image
from pathlib import Path

class EarlyStopping:
    def __init__(self, patience=3, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0

    def __call__(self, val_loss, model, path="best.pth"):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            torch.save(model.state_dict(), path)
        else:
            self.counter += 1

        return self.counter >= self.patience

class CatDogDataset(Dataset):
    def __init__(self, root, transform=None):
        self.files = list(Path(root).glob("*.jpg"))
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        img = Image.open(path).convert("RGB")

        label = 0 if path.name.startswith("cat") else 1

        if self.transform:
            img = self.transform(img)

        return img, label

# ===== Config =====
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64
EPOCHS = 100
LR = 1e-4
IMG_SIZE = 128
NUM_CLASSES = 2
generator = torch.Generator().manual_seed(42)
early_stopper = EarlyStopping(patience=8, min_delta=1e-3)

# ===== Transforms =====
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# ===== Model =====
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, NUM_CLASSES)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

if __name__ == '__main__':
    # ===== Dataset =====
    ds = CatDogDataset("/content/data/data/train", transform=transform)
    val_size = int(0.2 * len(ds))   # 20% for validation
    train_size = len(ds) - val_size
    train_ds, val_ds = random_split(ds, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=32, shuffle=False,  num_workers=2, pin_memory=True)

    model = CNN().to(DEVICE)

    # ===== Loss & Optimizer =====
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # ===== Train loop =====
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        val_loss = 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # ===== Validation =====
        model.eval()
        correct = 0
        total = 0
        total_loss = total_loss / len(train_loader)

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)

                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, preds = torch.max(outputs, 1)

                correct += (preds == labels).sum().item()
                total += labels.size(0)

        acc = correct / total
        val_loss = val_loss / len(val_loader)
        print(f"Epoch {epoch+1}: Loss={total_loss:.4f}, Val Loss={val_loss:.4f}, Val Acc={acc:.4f}")

        if early_stopper(val_loss, model):
            print("Stop training")
            break

    # ===== Save model =====
    torch.save(model.state_dict(), "cnn.pth")

    from PIL import Image

    model.load_state_dict(torch.load("best.pth"))
    model.eval()

    # img = Image.open("test.jpg")
    # img = transform(img).unsqueeze(0).to(DEVICE)
    #
    # with torch.no_grad():
    #     out = model(img)
    #     pred = out.argmax(1).item()
    #
    # print(train_ds.classes[pred])