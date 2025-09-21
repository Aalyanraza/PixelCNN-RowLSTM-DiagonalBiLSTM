
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import time
from tqdm import tqdm
import math

# Check for CUDA availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def save_unique_figure(fig, base_filename, **kwargs):
    filename = base_filename
    name, ext = os.path.splitext(base_filename)
    counter = 1
    while os.path.exists(filename):
        filename = f"{name}_{counter}{ext}"
        counter += 1
    fig.savefig(filename, **kwargs)
    print(f"Saved figure as {filename}")

# ================================
# CIFAR-10 Dataset Loading
# ================================

def unpickle(file):
    """Load CIFAR-10 batch files"""
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict

class CIFAR10Dataset(Dataset):
    """Custom CIFAR-10 Dataset"""
    def __init__(self, data_dir, train=True):
        self.data = []
        self.targets = []

        if train:
            # Load training batches
            for i in range(1, 6):
                batch_file = os.path.join(data_dir, f'data_batch_{i}')
                batch_dict = unpickle(batch_file)
                self.data.append(batch_dict[b'data'])
                self.targets.extend(batch_dict[b'labels'])

            self.data = np.concatenate(self.data)
        else:
            # Load test batch
            test_file = os.path.join(data_dir, 'test_batch')
            test_dict = unpickle(test_file)
            self.data = test_dict[b'data']
            self.targets = test_dict[b'labels']

        # Reshape data to (N, 3, 32, 32) and normalize to [0, 1]
        self.data = self.data.reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
        self.targets = np.array(self.targets)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # For generative modeling, input and target are the same image
        image = torch.from_numpy(self.data[idx])
        return image, image

# ================================
# Masked Convolution Layer
# ================================

class MaskedConv2d(nn.Conv2d):
    """Masked convolution for autoregressive generation"""
    def __init__(self, mask_type, *args, **kwargs):
        super(MaskedConv2d, self).__init__(*args, **kwargs)
        assert mask_type in {'A', 'B'}
        self.mask_type = mask_type

        # Create mask
        self.register_buffer('mask', self.weight.data.clone())
        _, _, kH, kW = self.weight.size()
        self.mask.fill_(1)

        # Apply mask according to type
        self.mask[:, :, kH // 2, kW // 2 + (mask_type == 'B'):] = 0
        self.mask[:, :, kH // 2 + 1:] = 0

    def forward(self, x):
        self.weight.data *= self.mask
        return super(MaskedConv2d, self).forward(x)

# ================================
# PixelCNN Implementation
# ================================

class ResidualBlock(nn.Module):
    """Residual block for PixelCNN"""
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels // 2, 1)
        self.conv2 = MaskedConv2d('B', channels // 2, channels // 2, 3, padding=1)
        self.conv3 = nn.Conv2d(channels // 2, channels, 1)

    def forward(self, x):
        residual = x
        out = F.relu(self.conv1(x))
        out = F.relu(self.conv2(out))
        out = self.conv3(out)
        return out + residual

class PixelCNN(nn.Module):
    """PixelCNN model for image generation"""
    def __init__(self, n_channels=3, n_filters=128, n_layers=15):
        super(PixelCNN, self).__init__()

        # Initial masked convolution
        self.conv_in = MaskedConv2d('A', n_channels, n_filters, 7, padding=3)

        # Stack of residual blocks
        self.res_blocks = nn.ModuleList([
            ResidualBlock(n_filters) for _ in range(n_layers)
        ])

        # Output layers
        self.conv_out1 = nn.Conv2d(n_filters, 512, 1)
        self.conv_out2 = nn.Conv2d(512, n_channels * 256, 1)

    def forward(self, x):
        # Convert to discrete values (0-255)
        x_discrete = (x * 255).long()

        # Initial convolution
        h = F.relu(self.conv_in(x))

        # Apply residual blocks
        for block in self.res_blocks:
            h = block(h)

        # Output layers
        h = F.relu(self.conv_out1(h))
        logits = self.conv_out2(h)

        # Reshape for cross entropy: (B, 256, C, H, W)
        B, _, H, W = logits.shape
        logits = logits.view(B, 3, 256, H, W)

        return logits

# ================================
# Row LSTM Implementation
# ================================

class RowLSTMCell(nn.Module):
    """Row LSTM cell with masked convolutions"""
    def __init__(self, input_channels, hidden_channels):
        super(RowLSTMCell, self).__init__()
        self.hidden_channels = hidden_channels

        # Input-to-state convolution (k x 1)
        self.conv_ih = MaskedConv2d('B', input_channels, 4 * hidden_channels, 
                                   kernel_size=(3, 1), padding=(1, 0))

        # State-to-state convolution (3 x 1)
        self.conv_hh = nn.Conv2d(hidden_channels, 4 * hidden_channels, 
                               kernel_size=(3, 1), padding=(1, 0))

    def forward(self, input, hidden):
        h_prev, c_prev = hidden

        # Input-to-state
        gi = self.conv_ih(input)

        # State-to-state  
        gh = self.conv_hh(h_prev)

        # Gates
        i, f, o, g = torch.chunk(gi + gh, 4, dim=1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)

        # Update cell and hidden states
        c_new = f * c_prev + i * g
        h_new = o * torch.tanh(c_new)

        return h_new, (h_new, c_new)

class RowLSTM(nn.Module):
    """Row LSTM for sequential pixel generation"""
    def __init__(self, n_channels=3, hidden_channels=128, n_layers=12):
        super(RowLSTM, self).__init__()
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers

        # Initial convolution
        self.conv_in = MaskedConv2d('A', n_channels, hidden_channels, 7, padding=3)

        # LSTM layers
        self.lstm_layers = nn.ModuleList([
            RowLSTMCell(hidden_channels if i == 0 else hidden_channels, hidden_channels)
            for i in range(n_layers)
        ])

        # Residual connections
        self.residual_convs = nn.ModuleList([
            nn.Conv2d(hidden_channels, hidden_channels, 1) for _ in range(n_layers)
        ])

        # Output layers
        self.conv_out1 = nn.Conv2d(hidden_channels, 1024, 1)
        self.conv_out2 = nn.Conv2d(1024, n_channels * 256, 1)

    def forward(self, x):
        B, C, H, W = x.shape

        # Initial convolution
        h = F.relu(self.conv_in(x))

        # Initialize hidden states
        hidden_states = []
        for _ in range(self.n_layers):
            h_0 = torch.zeros(B, self.hidden_channels, H, W, device=x.device)
            c_0 = torch.zeros(B, self.hidden_channels, H, W, device=x.device)
            hidden_states.append((h_0, c_0))

        # Process through LSTM layers
        for i, (lstm_layer, res_conv) in enumerate(zip(self.lstm_layers, self.residual_convs)):
            residual = h
            h, hidden_states[i] = lstm_layer(h, hidden_states[i])
            h = h + res_conv(residual)  # Residual connection

        # Output layers
        h = F.relu(self.conv_out1(h))
        logits = self.conv_out2(h)

        # Reshape for cross entropy
        logits = logits.view(B, C, 256, H, W)

        return logits

# ================================
# Diagonal BiLSTM Implementation
# ================================

def skew(x):
    """Skew input for diagonal processing"""
    B, C, H, W = x.shape
    skewed = torch.zeros(B, C, H, H + W - 1, device=x.device)
    for i in range(H):
        skewed[:, :, i, i:i+W] = x[:, :, i, :]
    return skewed

def unskew(x):
    """Unskew output back to original shape"""
    B, C, H, skewed_W = x.shape
    W = skewed_W - H + 1
    unskewed = torch.zeros(B, C, H, W, device=x.device)
    for i in range(H):
        unskewed[:, :, i, :] = x[:, :, i, i:i+W]
    return unskewed

class DiagonalBiLSTMCell(nn.Module):
    """Diagonal BiLSTM cell"""
    def __init__(self, input_channels, hidden_channels):
        super(DiagonalBiLSTMCell, self).__init__()
        self.hidden_channels = hidden_channels

        # Input-to-state (1x1 convolution)
        self.conv_ih = nn.Conv2d(input_channels, 4 * hidden_channels, 1)

        # State-to-state (2x1 convolution for column-wise processing)
        self.conv_hh = nn.Conv2d(hidden_channels, 4 * hidden_channels, 
                               kernel_size=(2, 1), padding=(1, 0))

    def forward(self, input, hidden):
        h_prev, c_prev = hidden

        # Input-to-state
        gi = self.conv_ih(input)

        # State-to-state
        gh = self.conv_hh(h_prev)

        # If shapes mismatch along height or width (usually height), crop gh to match gi
        if gi.shape[2] != gh.shape[2]:
            min_height = min(gi.shape[2], gh.shape[2])
            gi = gi[:, :, :min_height, :]
            gh = gh[:, :, :min_height, :]


        # Gates
        i, f, o, g = torch.chunk(gi + gh, 4, dim=1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)

        # Update states
        c_new = f * c_prev + i * g
        h_new = o * torch.tanh(c_new)

        return h_new, (h_new, c_new)

class DiagonalBiLSTM(nn.Module):
    """Diagonal BiLSTM for global context modeling"""
    def __init__(self, n_channels=3, hidden_channels=128, n_layers=12):
        super(DiagonalBiLSTM, self).__init__()
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers

        # Initial convolution
        self.conv_in = MaskedConv2d('A', n_channels, hidden_channels, 7, padding=3)

        # BiLSTM layers (forward and backward)
        self.lstm_layers_fwd = nn.ModuleList([
            DiagonalBiLSTMCell(hidden_channels, hidden_channels)
            for _ in range(n_layers)
        ])

        self.lstm_layers_bwd = nn.ModuleList([
            DiagonalBiLSTMCell(hidden_channels, hidden_channels)
            for _ in range(n_layers)
        ])

        # Residual connections
        self.residual_convs = nn.ModuleList([
            nn.Conv2d(hidden_channels, hidden_channels, 1) for _ in range(n_layers)
        ])

        # Output layers
        self.conv_out1 = nn.Conv2d(hidden_channels, 1024, 1)
        self.conv_out2 = nn.Conv2d(1024, n_channels * 256, 1)

    def forward(self, x):
        B, C, H, W = x.shape

        # Initial convolution
        h = F.relu(self.conv_in(x))

        # Skew for diagonal processing
        h_skewed = skew(h)
        _, _, _, skewed_W = h_skewed.shape

        # Initialize hidden states
        hidden_states_fwd = []
        hidden_states_bwd = []
        for _ in range(self.n_layers):
            h_0 = torch.zeros(B, self.hidden_channels, H, skewed_W, device=x.device)
            c_0 = torch.zeros(B, self.hidden_channels, H, skewed_W, device=x.device)
            hidden_states_fwd.append((h_0, c_0))
            hidden_states_bwd.append((h_0.clone(), c_0.clone()))

        # Process through BiLSTM layers
        for i in range(self.n_layers):
            residual = h_skewed

            # Forward pass
            h_fwd, hidden_states_fwd[i] = self.lstm_layers_fwd[i](h_skewed, hidden_states_fwd[i])

            # Backward pass (flip and process)
            h_skewed_flipped = torch.flip(h_skewed, [3])
            h_bwd, _ = self.lstm_layers_bwd[i](h_skewed_flipped, hidden_states_bwd[i])
            h_bwd = torch.flip(h_bwd, [3])

            # Combine forward and backward
            h_skewed = h_fwd + h_bwd
            h_skewed = h_skewed + self.residual_convs[i](residual)  # Residual connection

        # Unskew back to original shape
        h = unskew(h_skewed)

        # Output layers
        h = F.relu(self.conv_out1(h))
        logits = self.conv_out2(h)

        # Reshape for cross entropy
        logits = logits.view(B, C, 256, H, W)

        return logits

# ================================
# Loss Function
# ================================

def compute_loss(logits, targets):
    """Compute negative log-likelihood loss"""
    B, C, _, H, W = logits.shape

    # Convert targets to discrete values
    targets_discrete = (targets * 255).long().clamp(0, 255)

    # Compute cross entropy for each channel
    loss = 0
    for c in range(C):
        loss += F.cross_entropy(logits[:, c], targets_discrete[:, c])

    return loss

# ================================
# Training Functions
# ================================

def train_model(model, train_loader, val_loader, num_epochs=50, learning_rate=1e-3):
    """Train the model with mixed precision"""
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scaler = GradScaler()

    train_losses = []
    val_losses = []

    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()

            # Mixed precision forward pass
            with autocast():
                logits = model(data)
                loss = compute_loss(logits, target)

            # Mixed precision backward pass
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            num_batches += 1

            # Update progress bar
            pbar.set_postfix({'Loss': f'{loss.item():.4f}'})

            # Break early for demonstration (remove for full training)
            if batch_idx >= 50:  # Only train on first 50 batches per epoch
                break

        avg_train_loss = train_loss / num_batches
        train_losses.append(avg_train_loss)

        # Validation
        model.eval()
        val_loss = 0
        num_val_batches = 0

        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(val_loader):
                data, target = data.to(device), target.to(device)

                with autocast():
                    logits = model(data)
                    loss = compute_loss(logits, target)

                val_loss += loss.item()
                num_val_batches += 1

                # Break early for demonstration
                if batch_idx >= 10:
                    break

        avg_val_loss = val_loss / num_val_batches
        val_losses.append(avg_val_loss)

        print(f'Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}, Val Loss = {avg_val_loss:.4f}')

    return train_losses, val_losses

def evaluate_model(model, test_loader):
    """Evaluate model and compute bits per dimension"""
    model.eval()
    total_loss = 0
    total_samples = 0

    with torch.no_grad():
        for data, target in tqdm(test_loader, desc='Evaluating'):
            data, target = data.to(device), target.to(device)

            with autocast():
                logits = model(data)
                loss = compute_loss(logits, target)

            total_loss += loss.item() * data.size(0)
            total_samples += data.size(0)

    avg_loss = total_loss / total_samples
    bits_per_dim = avg_loss / (32 * 32 * 3 * math.log(2))

    return avg_loss, bits_per_dim

# ================================
# Main Execution Code
# ================================

def main():

    print(f"Using device: {device}")

    # Data loading
    print("Loading CIFAR-10 dataset...")
    data_dir = "dataset"  # Update this path

    # Check if dataset exists
    if not os.path.exists(data_dir):
        print(f"Dataset directory {data_dir} not found!")
        print("Please make sure the CIFAR-10 dataset is in the 'dataset' folder")
        return

    # Create datasets
    train_dataset = CIFAR10Dataset(data_dir, train=True)
    test_dataset = CIFAR10Dataset(data_dir, train=False)

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    # Create validation split
    val_size = len(train_dataset) // 10
    train_size = len(train_dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(train_dataset, [train_size, val_size])
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

    # Initialize models
    print("\nInitializing models...")
    models = {
        'PixelCNN': PixelCNN(n_filters=64, n_layers=8),  # Reduced for faster training
        'Row LSTM': RowLSTM(hidden_channels=64, n_layers=6),  # Reduced for faster training
        'Diagonal BiLSTM': DiagonalBiLSTM(hidden_channels=64, n_layers=6)  # Reduced for faster training
    }

    # Training parameters
    num_epochs = 20  # Reduced for demonstration
    learning_rate = 1e-3

    results = {}

    # Train each model
    for model_name, model in models.items():
        print(f"\n{'='*50}")
        print(f"Training {model_name}")
        print(f"{'='*50}")

        start_time = time.time()
        train_losses, val_losses = train_model(
            model, train_loader, val_loader, 
            num_epochs=num_epochs, 
            learning_rate=learning_rate
        )
        training_time = time.time() - start_time

        print(f"Training completed in {training_time:.2f} seconds")

        # Evaluate model
        print(f"Evaluating {model_name}...")
        test_loss, bits_per_dim = evaluate_model(model, test_loader)

        results[model_name] = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'test_loss': test_loss,
            'bits_per_dim': bits_per_dim,
            'training_time': training_time
        }

        print(f"{model_name} Results:")
        print(f"  Test Loss: {test_loss:.4f}")
        print(f"  Bits per Dimension: {bits_per_dim:.4f}")
        print(f"  Training Time: {training_time:.2f}s")

    # Create comparison plots
    plt.figure(figsize=(15, 5))

    # Training curves
    plt.subplot(1, 3, 1)
    for model_name, result in results.items():
        plt.plot(result['train_losses'], label=f'{model_name} Train', linestyle='-')
        plt.plot(result['val_losses'], label=f'{model_name} Val', linestyle='--')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)

    # Test performance comparison
    plt.subplot(1, 3, 2)
    model_names = list(results.keys())
    test_losses = [results[name]['test_loss'] for name in model_names]
    plt.bar(model_names, test_losses)
    plt.xlabel('Model')
    plt.ylabel('Test Loss')
    plt.title('Test Loss Comparison')
    plt.xticks(rotation=45)

    # Bits per dimension comparison
    plt.subplot(1, 3, 3)
    bits_per_dim = [results[name]['bits_per_dim'] for name in model_names]
    plt.bar(model_names, bits_per_dim)
    plt.xlabel('Model')
    plt.ylabel('Bits per Dimension')
    plt.title('Bits per Dimension Comparison')
    plt.xticks(rotation=45)

    plt.tight_layout()
    save_unique_figure(plt, 'model_comparison.png', dpi=300, bbox_inches='tight')

    # Print final comparison table
    print(f"\n{'='*80}")
    print("FINAL RESULTS COMPARISON")
    print(f"{'='*80}")
    print(f"{'Model':<20} {'Test Loss':<15} {'Bits/Dim':<15} {'Train Time (s)':<15}")
    print(f"{'-'*65}")

    for model_name, result in results.items():
        print(f"{model_name:<20} {result['test_loss']:<15.4f} {result['bits_per_dim']:<15.4f} {result['training_time']:<15.2f}")

    print(f"\nBest performing model: {min(results.keys(), key=lambda k: results[k]['bits_per_dim'])}")

if __name__ == "__main__":
    main()
