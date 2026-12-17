import torch 
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets,transforms,models
from torch.utils.data import Subset
from torchsummary import summary
import numpy as np
import matplotlib.pyplot as plt

batch_size = 32
device = torch.device('cpu')

transform = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
])

train_full = datasets.FashionMNIST('data',train=True,download=True,transform=transform)
test_full = datasets.FashionMNIST('data',train=False,download=True,transform=transform)

n = 100
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full)//n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full)//n, replace=False)

train_loader = torch.utils.data.DataLoader(Subset(train_full, train_idx), batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(Subset(test_full, test_idx), batch_size=batch_size, shuffle=False)

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)        
model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-4)

epochs = 10
accs, losses = [], []
print("starting training...")
for epoch in range(epochs):
    model.train()
    print("Training, Epoch {}/{}".format(epoch+1, epochs))
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        output = model(x)                   
        loss = F.cross_entropy(output, y)
        loss.backward()
        optimizer.step()
        print('Training step completed, Loss: {:.4f}'.format(loss.item()))

    model.eval()
    print("Evaluating, Epoch {}/{}".format(epoch+1, epochs))
    correct, total_loss = 0, 0.
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            output = model(x)                
            total_loss += F.cross_entropy(output, y).item()
            correct += (output.argmax(1) == y).sum().item()
            print('Evaluation step completed, Batch Loss: {:.4f}'.format(F.cross_entropy(output, y).item()))

    acc = correct / len(test_loader.dataset)
    avg_loss = total_loss / len(test_loader)
    accs.append(acc)
    losses.append(avg_loss)
    print(f'Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Accuracy: {acc:.4f}')

