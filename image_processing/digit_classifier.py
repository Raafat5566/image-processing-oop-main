import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ---------- PARAMETERS ----------
data_dir = "Numbers_images_dataset"
image_size = (28, 28)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
early_stop_patience = 5
max_epochs = 1000

# ---------- DATA LOADING WITH AUGMENTATION ----------
labels = sorted(os.listdir(data_dir))
label_dict = {label: idx for idx, label in enumerate(labels)}
inv_label_dict = {v: k for k, v in label_dict.items()}
data = []

transform = transforms.Compose([
    transforms.Resize(image_size),
    transforms.Grayscale(),
    transforms.RandomRotation(10),
    transforms.RandomAffine(0, translate=(0.1, 0.1)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor()
])

for label in labels:
    label_path = os.path.join(data_dir, label)
    for image_file in os.listdir(label_path):
        if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_path = os.path.join(label_path, image_file)
            img = Image.open(image_path)
            img_tensor = transform(img)
            data.append((img_tensor, label_dict[label]))

images, labels_encoded = zip(*data)
images = torch.stack(images)
labels_encoded = torch.tensor(labels_encoded)

# ---------- SPLIT: 70% train, 15% val, 15% test ----------
X_train, X_temp, y_train, y_temp = train_test_split(images, labels_encoded, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# ---------- MODEL DEFINITION ----------
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x

model = CNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)

# ---------- TRAINING with EARLY STOPPING and SCHEDULER ----------
train_losses = []
val_losses = []
best_val_loss = float('inf')
patience_counter = 0

for epoch in range(max_epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train.to(device))
    loss = criterion(outputs, y_train.to(device))
    loss.backward()
    optimizer.step()

    train_losses.append(loss.item())

    model.eval()
    with torch.no_grad():
        val_outputs = model(X_val.to(device))
        val_loss = criterion(val_outputs, y_val.to(device)).item()
        val_preds = torch.argmax(val_outputs, dim=1)
        val_acc = (val_preds == y_val.to(device)).float().mean().item()

    val_losses.append(val_loss)
    scheduler.step(val_loss)

    print(f"Epoch {epoch+1}/{max_epochs} - Train Loss: {loss.item():.4f} - Val Loss: {val_loss:.4f} - Val Acc: {val_acc*100:.2f}%")
    print(f"Current learning rate: {optimizer.param_groups[0]['lr']}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), "best_model.pt")
    else:
        patience_counter += 1
        if patience_counter >= early_stop_patience:
            print("⏹️ Early stopping triggered.")
            break

# ---------- LOAD BEST MODEL ----------
model.load_state_dict(torch.load("best_model.pt"))

# ---------- PLOT LOSS ----------
plt.plot(train_losses, label='Training Loss')
plt.plot(val_losses, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training vs Validation Loss')
plt.legend()
plt.grid(True)
plt.show()

# ---------- EVALUATION ----------
model.eval()
with torch.no_grad():
    outputs = model(X_test.to(device))
    loss = criterion(outputs, y_test.to(device)).item()
    predictions = torch.argmax(outputs, dim=1)
    accuracy = (predictions == y_test.to(device)).float().mean().item()

print(f"Test Accuracy: {accuracy * 100:.2f}%, Loss: {loss:.4f}")

# ---------- CONFUSION MATRIX ----------
cm = confusion_matrix(y_test.cpu(), predictions.cpu())
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=sorted(label_dict.keys()))
disp.plot(cmap='viridis', xticks_rotation=45)
plt.title("Confusion Matrix")
plt.grid(False)
plt.show()

# ---------- PREDICTION ----------
sample_index = 0
sample_img = X_test[sample_index].unsqueeze(0).to(device)
pred = model(sample_img)
predicted_class = torch.argmax(pred).item()

print(f"True Label: {inv_label_dict[y_test[sample_index].item()]}, Predicted: {inv_label_dict[predicted_class]}")
plt.imshow(X_test[sample_index].squeeze(), cmap='gray')
plt.title(f"Predicted: {inv_label_dict[predicted_class]}")
plt.axis('off')
plt.show()
