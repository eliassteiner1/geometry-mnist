import numpy as np 
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from geometry_mnist.paths import ROOT
from geometry_mnist.knotscramble.chain import arc_length_resample_batched

class KnotMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        
        self.body = nn.Sequential(
            nn.Linear(1024*3, 1024*3), nn.ReLU(),
            nn.Linear(1024*3, 1024*3), nn.ReLU(),
            nn.Linear(1024*3, 1024*3), nn.ReLU(),
            # nn.Linear(1024*3, 1024*3), nn.ReLU(),
            # nn.Linear(1024*3, 1024*3), nn.ReLU(),
            # nn.Linear(1024*3, 1024*3), nn.ReLU(),
            # nn.Linear(1024*3, 1024*3), nn.ReLU(),
        )
        
        self.head = nn.Sequential(
            nn.Linear(1024*3, 10)
        )
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.body(x)
        x = self.head(x)
        return x


class KnotTransformer(nn.Module):
    """Transformer encoder over the 1024 points of a chain.

    Without positional embeddings (default) the model is permutation invariant:
    attention is permutation equivariant and the mean pool at the end removes
    the order. With use_pos_emb=True it sees the chain order as well.
    """

    def __init__(
        self,
        seq_len: int = 256,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        n_classes: int = 10,
        dropout: float = 0.0,
        use_pos_emb: bool = False,
    ) -> None:
        super().__init__()

        self.embed = nn.Linear(3, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02) if use_pos_emb else None

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.shape[0], -1, 3)  # accepts (B, 1024*3) or (B, 1024, 3)
        x = self.embed(x)
        if self.pos_emb is not None:
            x = x + self.pos_emb
        x = self.encoder(x)
        x = self.norm(x).mean(dim=1)  # mean pool over points
        return self.head(x)


if __name__ == "__main__":
    
    # ========== "args"
    data_path = ROOT/"data_generated/scrambled/run_01"
    device = "cuda"
    train_split = 0.8
    n_epochs = 50
    batch_size = 256
    # ========== load and prepare data
    files = data_path.glob("*.npy")
    
    data = []
    targets = []
    for i, f in enumerate(files):
        raw = np.load(f)
        data += list(raw)
        targets += [i]*len(raw)
    data = np.stack(data)
    targets = np.stack(targets)
    
    data = arc_length_resample_batched(torch.as_tensor(data), n_resample=256).numpy() # downsample
    
    # normalize
    data = data - data.mean(axis=(0, 1), keepdims=True)
    data = data / data.std(axis=(0, 1), keepdims=True)
    
    perm = torch.randperm(len(data), generator=torch.Generator().manual_seed(0)) # random shuffle data before split
    data = torch.as_tensor(data, dtype=torch.float32).to(device)[perm]
    targets = torch.as_tensor(targets, dtype=torch.long).to(device)[perm]
    
    # ========== training objects
    loss_function = nn.CrossEntropyLoss(reduction="mean")
    network = KnotTransformer(use_pos_emb=True).to(device)
    optimizer = torch.optim.Adam(params=network.parameters(), lr=1e-4)
    
    # ========== training loop
    n_train = int(0.8 * len(data))
    n_valid = int(len(data) - n_train)
    
    
    for ep in range(n_epochs):
        train_indices = torch.randperm(n_train, device=device)
        network.train()
        total_loss_train = 0.0
        
        for batch_start in tqdm(range(0, n_train, batch_size)):
            batch_indices = train_indices[batch_start:batch_start+batch_size]

            optimizer.zero_grad()
            pred = network(data[batch_indices].view(-1, 256*3))
            loss = loss_function(pred, targets[batch_indices])
            loss.backward()
            optimizer.step()
            
            total_loss_train += loss.detach() * len(batch_indices)
        
        # validation
        with torch.no_grad():
            valid_indices = torch.arange(n_valid, device=device) + n_train
            network.eval()
            total_loss_valid = 0.0
            total_correct = 0
            
            for batch_start in range(0, n_valid, 100):
                batch_indices = valid_indices[batch_start:batch_start+100]

                pred = network(data[batch_indices].view(-1, 256*3))
                loss = loss_function(pred, targets[batch_indices])
                
                total_loss_valid += loss * len(batch_indices)
                pred_labels = torch.argmax(pred, dim=1)
                total_correct += (pred_labels == targets[batch_indices]).sum().item()
        
        # loggin
        print(
            f"epoch {ep+1:03d}: "
            f"[l_train = {(total_loss_train/n_train).item():.4f}] "
            f"[l_valid = {(total_loss_valid/n_valid).item():.4f}] "
            f"[acc = {(total_correct/n_valid)*100:.2f}%] " 
        )