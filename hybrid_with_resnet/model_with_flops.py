import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torch.utils.data import DataLoader
import torchvision.models as models
from torchvision import datasets, transforms
from tqdm import tqdm
import torch.optim as optim
import os
from calflops import calculate_flops
import torch.nn.functional as F
from pytorch_wavelets import DWTForward 

# positional embedding
def posemb_sincos_2d(h, w, dim, temperature: int = 10000, dtype=torch.float32):
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    assert (dim % 4) == 0, "feature dimension must be multiple of 4 for sincos emb"
    omega = torch.arange(dim // 4) / (dim // 4 - 1)
    omega = 1.0 / (temperature ** omega)

    y = y.flatten()[:, None] * omega[None, :]
    x = x.flatten()[:, None] * omega[None, :]
    pe = torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=1)
    return pe.type(dtype)

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList([
                    Attention(dim, heads=heads, dim_head=dim_head),
                    FeedForward(dim, mlp_dim)
                ])
            )
    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)

class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.norm = nn.LayerNorm(dim)

        self.attend = nn.Softmax(dim=-1)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, x):
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.attend(dots)

        out = torch.matmul(attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
    def forward(self, x):
        return self.net(x)


# -------------------------
# Token Reduction Module
# -------------------------
class TokenReduction(nn.Module):
    def __init__(self, dim, k=2):
        """
        dim: embedding dimension
        k: kernel size and stride (downsampling factor)
        """
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=k,
            stride=k
        )

    def forward(self, x):
        # x: [batch, n, dim] where n = h * w
        b, n, d = x.shape
        h = w = int(n ** 0.5)  # assume square grid of patches
        x = x.transpose(1, 2).reshape(b, d, h, w)  # -> [b, d, h, w]

        # reduce with convolution
        x = self.conv(x)  # -> [b, d, h/k, w/k]

        # back to sequence form
        x = x.flatten(2).transpose(1, 2)  # -> [b, n', d]
        return x


# -------------------------
# NEW Token Reduction Module
# -------------------------
class WaveletTokenReduction(nn.Module):
    def __init__(self, dim, wave='haar', reduction_level=1):
        """
        dim: The feature dimension (e.g., 256)
        wave: The wavelet to use (e.g., 'haar', 'db1')
        reduction_level: The number of DWT levels (J)
        """
        super().__init__()
        self.dwt = DWTForward(J=reduction_level, mode='symmetric', wave=wave)
        self.dim = dim

    def forward(self, x):
        # x shape is (b, n, d) - e.g., (B, 49, 256)
        b, n, d = x.shape
        h = w = int(n ** 0.5)

        # Reshape to (b, d, h, w) for 2D convolution/wavelet
        x = x.transpose(1, 2).reshape(b, d, h, w)

        # --- Padding for odd dimensions ---
        # DWT works best on even-sized inputs. Pad 7x7 -> 8x8
        pad_h = (h % 2)
        pad_w = (w % 2)
        # Pad (right, left, bottom, top)
        if pad_h != 0 or pad_w != 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), "reflect")

        # --- Apply DWT ---
        # Yl is the LL band (approximation)
        # Yh is a list of [LH, HL, HH] bands (details)
        Yl, Yh = self.dwt(x)

        # Yl shape will be (b, d, h/2, w/2) - e.g., (B, 256, 4, 4)
        
        # Flatten back to (b, n_new, d)
        # (B, 256, 4, 4) -> (B, 256, 16) -> (B, 16, 256)
        x_reduced = Yl.flatten(2).transpose(1, 2)
        
        return x_reduced


# -------------------------
# CNN + ViT
# -------------------------
class CNN_ViT(nn.Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth,
                 heads, mlp_dim, channels=3, dim_head=64, reduction_k=None):
        super().__init__()

        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.cnn = nn.Sequential(*list(resnet.children())[:-2])
        
        cnn_out_channels = 512 
        feature_map_size = image_size // 32 

        patch_dim = cnn_out_channels * patch_size * patch_size
        self.to_patch_embedding = nn.Sequential(
            Rearrange(f"b c (h p1) (w p2) -> b (h w) (p1 p2 c)", 
                      p1=patch_size, p2=patch_size),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )

        num_patches = (feature_map_size // patch_size) ** 2
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))

        self.reduction = WaveletTokenReduction(dim, wave='haar', reduction_level=1)
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim)
        
        self.to_latent = nn.Identity()
        self.linear_head = nn.Linear(dim, num_classes)

    def forward(self, img):
        device = img.device
        x = self.cnn(img)
        x = self.to_patch_embedding(x)
        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=b)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, :(n + 1)]
        
        cls_token_out = x[:, :1]
        patch_tokens = x[:, 1:]
        
        reduced_patch_tokens = self.reduction(patch_tokens)
        
        x = torch.cat((cls_token_out, reduced_patch_tokens), dim=1)
        
        x = self.transformer(x)
        
        cls_output = x[:, 0]
        
        x = self.to_latent(cls_output)
        return self.linear_head(x)


# --- Main Execution Block ---
if __name__ == '__main__':

    torch.multiprocessing.freeze_support()

    # --- 1. Setup and Configuration ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if not os.path.exists("./dataset_split"):
        print("Creating placeholder data directories...")
        os.makedirs("dataset_split/train/class_a", exist_ok=True)
        os.makedirs("dataset_split/train/class_b", exist_ok=True)
        os.makedirs("dataset_split/test/class_a", exist_ok=True)
        os.makedirs("dataset_split/test/class_b", exist_ok=True)
        print("Please place your training and test images in './dataset_split/...'")
        
    data_dir = "./dataset_split/"
    train_dir = data_dir + "train"
    test_dir = data_dir + "test"

    save_path = "model_with_flops.pth"

    # --- 2. Data Loading and Preprocessing ---
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])

    test_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
    test_dataset = datasets.ImageFolder(test_dir, transform=test_transforms)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    num_classes = len(train_dataset.classes)
    print("Classes:", train_dataset.classes)
    if num_classes == 0:
        print("\nERROR: No data found. Exiting.")
        exit()

    # --- 3. FLOPs and Parameter Calculation ---
    print("\n--- Calculating Model Complexity ---")
    input_shape = (1, 3, 224, 224) # Batch size of 1 for calculation
    
    # Model with Token Reduction
    model_with_reduction = CNN_ViT(
        image_size=224, patch_size=1, num_classes=num_classes,
        dim=256, depth=6, heads=8, mlp_dim=512, reduction_k=2
    )
    flops, macs, params = calculate_flops(model=model_with_reduction, input_shape=input_shape, output_as_string=True, output_precision=4)
    print(f"Model with Token Reduction (k=2): \n  FLOPs: {flops}\n  Params: {params}\n")

    # Model without Token Reduction
    model_without_reduction = CNN_ViT(
        image_size=224, patch_size=1, num_classes=num_classes,
        dim=256, depth=6, heads=8, mlp_dim=512, reduction_k=None
    )
    flops, macs, params = calculate_flops(model=model_without_reduction, input_shape=input_shape, output_as_string=True, output_precision=4)
    print(f"Model without Token Reduction: \n  FLOPs: {flops}\n  Params: {params}\n")
    print("------------------------------------\n")


    # --- 4. Model Initialization for Training ---
    # We will train the model WITH token reduction
    model = CNN_ViT(
        image_size=224,
        patch_size=1,       
        num_classes=num_classes,
        dim=256,
        depth=6,
        heads=8,
        mlp_dim=512,
        reduction_k=2 # Using token reduction for training
    ).to(device)

    # --- 5. Loss Function and Optimizer ---
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-5)
    
    # --- 6. Training Loop ---
    best_acc = 0.0
    num_epochs = 10 

    print("--- Starting Model Training ---")
    for epoch in range(num_epochs):
        model.train()
        total_loss, correct = 0, 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Training]", unit="batch")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        train_acc = correct / len(train_dataset)

        # Validation
        model.eval()
        val_correct, val_loss = 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                val_loss += criterion(outputs, labels).item()
                val_correct += (outputs.argmax(1) == labels).sum().item()

        val_acc = val_correct / len(test_dataset)
        val_loss /= len(test_loader)

        print(f"Epoch {epoch+1}/{num_epochs}: Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}, Val Loss={val_loss:.4f}")

        # Save Best Model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"✅ Saved new best model to {save_path} with val_acc={val_acc:.4f}")

    # --- 7. Final Evaluation on Test Set ---
    print("\n--- Finished Training ---")
    print(f"Loading best model from {save_path} for final evaluation...")
    
    model.load_state_dict(torch.load(save_path))
    model.eval()
    
    correct = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()

    test_acc = correct / len(test_dataset)
    print(f"🏆 Final Test Accuracy (Best Model): {test_acc:.4f}")