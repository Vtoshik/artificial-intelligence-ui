import torch as pt
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import time

# Transform data into tensors and normalize it
transform = transforms.Compose([
    transforms.ToTensor(),
])

# Load train and test data
mnist_trainset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
mnist_testset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# Create data loaders with batch size of 64
train_loader = DataLoader(mnist_trainset, batch_size=64, shuffle=True)
test_loader = DataLoader(mnist_testset, batch_size=64, shuffle=False)

# Hyperparameters
n_epochs = 5
learning_rate = 0.1
momentum = 0.9

# Model definition
class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10)   
        )

    def forward(self, x):
        return self.model(x)

# Training function
def train_MLP_model(model, optimizer, loss_function, train_loader, test_loader, epochs):
    # Lists to store loss and accuracy
    train_loss = []
    test_loss = []
    accuracy = []

    # Training loop
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0 # Variable to store loss for that epoch
        # Training model on train data in batches
        for images, labels in train_loader:
            optimizer.zero_grad() # Clear gradients
            outputs = model(images)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        train_loss.append(running_loss / len(train_loader))

        model.eval()
        correct = 0
        total = 0
        running_loss = 0.0
        # Evaluating model on test data
        with pt.no_grad():
            for images, labels in test_loader:
                outputs = model(images)
                loss = loss_function(outputs, labels)
                running_loss += loss.item()
                _, predicted = pt.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        test_loss.append(running_loss / len(test_loader))
        accuracy.append(100 * correct / total)

    return train_loss, test_loss, accuracy

# Plotting function
def plot_metrics(train_loss, test_loss, accuracy, title):
    epochs = range(1, len(train_loss) + 1)
    plt.figure(figsize=(12, 6))
    
    # Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_loss, label='Train Loss')
    plt.plot(epochs, test_loss, label='Test Loss')
    plt.title(f"{title} - Loss")
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    # Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, accuracy, label='Accuracy')
    plt.title(f"{title} - Accuracy")
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.show()

# Plotting confusion matrix
def plot_confusion_matrix(model, test_loader):
    model.eval()
    y_true = []
    y_pred = []
    with pt.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = pt.max(outputs, 1)
            y_true.extend(labels)
            y_pred.extend(predicted)
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=[str(i) for i in range(10)])
    disp.plot()
    plt.title("Confusion Matrix")
    plt.show()

# Initialize weights for the model
def initialize_weights(model):
    for layer in model.children():
        if hasattr(layer, 'reset_parameters'):
            layer.reset_parameters()

def main():
    results = {} # Dictionary to store results
    start = time.time()
    # Train and evaluate with Adam optimizer
    network_adam = MLP()
    initialize_weights(network_adam)
    Adam_optimizer = optim.Adam(network_adam.parameters(), lr=0.001)
    results["Adam"] = train_MLP_model(network_adam, Adam_optimizer, nn.CrossEntropyLoss(), train_loader, test_loader, n_epochs)

    # Train and evaluate with SGD without momentum
    network_sgd = MLP()
    initialize_weights(network_sgd)
    SGD_optimizer = optim.SGD(network_sgd.parameters(), lr=learning_rate)
    #results["SGD"] = train_MLP_model(network_sgd, SGD_optimizer, nn.CrossEntropyLoss(), train_loader, test_loader, n_epochs)

    # Train and evaluate with SGD with momentum
    network_sgd_momentum = MLP()
    initialize_weights(network_sgd_momentum)
    SGD_momentum_optimizer = optim.SGD(network_sgd_momentum.parameters(), lr=0.01, momentum=momentum)
    #results["SGD with momentum"] = train_MLP_model(network_sgd_momentum, SGD_momentum_optimizer, nn.CrossEntropyLoss(), train_loader, test_loader, n_epochs)

    end = time.time()
    print(f"Training time: {end - start:.2f} seconds")

    # Plotting results
    for name, (train_loss, test_loss, accuracy) in results.items():
        plot_metrics(train_loss, test_loss, accuracy, name)

    # Final evaluation
    print("Final accuracies:")
    for name, (train_loss, test_loss, accuracy) in results.items():
        print(f"{name}: Train: {train_loss[-1]:.5f}, Test: {test_loss[-1]:.5f}, Accuracy: {accuracy[-1]:.2f}%")

    # Plotting confusion matrix for best model
    best_model = max(results, key=lambda x: results[x][2][-1])
    print(f"Best model: {best_model}")
    plot_confusion_matrix(network_sgd_momentum, test_loader)

main()