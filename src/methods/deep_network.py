import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(100)


class MLP(nn.Module):
    """
    An MLP network which does classification.
    It should not use any convolutional layers.
    """
    def __init__(self, input_size, n_classes, dropout=0.5):
        """
        Initialize the network.
        Arguments:
            input_size (int): size of the input
            n_classes (int): number of classes to predict
        """
        super().__init__()
        self.l1 = nn.Linear(input_size, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.l2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.l3 = nn.Linear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(128, n_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        """
        Predict the class of a batch of samples with the model.
        Arguments:
            x (tensor): input batch of shape (N, D)
        Returns:
            preds (tensor): logits of predictions of shape (N, C)
        """
        x = self.dropout(self.relu(self.bn1(self.l1(x))))
        x = self.dropout(self.relu(self.bn2(self.l2(x))))
        x = self.dropout(self.relu(self.bn3(self.l3(x))))
        return self.output(x)


class CNN(nn.Module):
    """
    A CNN which does classification.
    It should use at least one convolutional layer.
    """
    def __init__(self, input_channels, n_classes, dropout=0.5):
        """
        Initialize the network.
        Arguments:
            input_channels (int): number of channels in the input
            n_classes (int): number of classes to predict
        """
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.output = nn.Linear(128, n_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        """
        Predict the class of a batch of samples with the model.
        Arguments:
            x (tensor): input batch of shape (N, Ch, H, W)
        Returns:
            preds (tensor): logits of predictions of shape (N, C)
        """
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = x.view(x.size(0), -1)
        x = self.dropout(self.relu(self.fc1(x)))
        return self.output(x)


class Trainer:
    """
    Trainer class for the deep networks.
    It will also serve as an interface between numpy and pytorch.
    """
    def __init__(self, model, lr, epochs, batch_size, device=None):
        """
        Initialize the trainer object for a given model.
        """
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def train_all(self, dataloader):
        """
        Fully train the model over the epochs.
        """
        for ep in range(self.epochs):
            self.train_one_epoch(dataloader, ep)

    def train_one_epoch(self, dataloader, ep):
        """
        Train the model for ONE epoch.
        """
        self.model.train()
        total_loss = 0.0
        for x_batch, y_batch in dataloader:
            x_batch, y_batch = x_batch.to(self.device), y_batch.to(self.device).long()

            self.optimizer.zero_grad()
            outputs = self.model(x_batch)
            loss = self.criterion(outputs, y_batch)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {ep+1}/{self.epochs} - Loss: {avg_loss:.4f}")

    def predict_torch(self, dataloader):
        """
        Predict the validation/test dataloader labels using the model.
        """
        self.model.eval()
        all_preds = []
        with torch.no_grad():
            for batch in dataloader:
                x = batch[0].to(self.device)
                outputs = self.model(x)
                preds = torch.argmax(outputs, dim=1)
                all_preds.append(preds)
        return torch.cat(all_preds)

    def fit(self, training_data, training_labels):
        """
        Trains the model, returns predicted labels for training data.
        """
        dataset = TensorDataset(
            torch.from_numpy(training_data).float(),
            torch.from_numpy(training_labels).long()
        )
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        self.train_all(dataloader)
        return self.predict(training_data)

    def predict(self, test_data):
        """
        Runs prediction on the test data.
        """
        dataset = TensorDataset(torch.from_numpy(test_data).float())
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        return self.predict_torch(dataloader).cpu().numpy()