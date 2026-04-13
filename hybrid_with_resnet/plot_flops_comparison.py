import torch
from torch import nn
import torch.nn.functional as F
import torchvision.models as models
from einops.layers.torch import Rearrange
from einops import rearrange, repeat
from calflops import calculate_flops
import matplotlib.pyplot as plt
import numpy as np
import os

# --- Required for Wavelet Reduction ---
try:
    from pytorch_wavelets import DWTForward
except ImportError:
    print("Error: pytorch_wavelets not found.")
    print("Please run: pip install pytorch_wavelets")
    exit()

# Set KMP_DUPLICATE_LIB_OK to avoid OMP error on some systems
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# -----------------------------------------------------------
# --- 1. ALL MODEL CLASS DEFINITIONS
# -----------------------------------------------------------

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

# --- Reduction Module 1: Convolutional ---
class TokenReduction(nn.Module):
    def __init__(self, dim, k=2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=k, stride=k)

    def forward(self, x):
        b, n, d = x.shape
        h = w = int(n ** 0.5)
        x = x.transpose(1, 2).reshape(b, d, h, w)
        x = self.conv(x)
        x = x.flatten(2).transpose(1, 2)
        return x

# --- Reduction Module 2: Wavelet ---
class WaveletTokenReduction(nn.Module):
    def __init__(self, dim, wave='haar', reduction_level=1):
        super().__init__()
        self.dwt = DWTForward(J=reduction_level, mode='symmetric', wave=wave)
        self.dim = dim

    def forward(self, x):
        b, n, d = x.shape
        h = w = int(n ** 0.5)
        x = x.transpose(1, 2).reshape(b, d, h, w)
        
        # Pad 7x7 -> 8x8 for DWT
        pad_h = (h % 2)
        pad_w = (w % 2)
        if pad_h != 0 or pad_w != 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), "reflect")
            
        Yl, Yh = self.dwt(x) # Yl is LL, Yh is [LH, HL, HH]
        x_reduced = Yl.flatten(2).transpose(1, 2)
        return x_reduced

# --- Main CNN_ViT Model ---
# *** MODIFIED to select reduction type ***
class CNN_ViT(nn.Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth,
                 heads, mlp_dim, channels=3, dim_head=64, 
                 reduction_type=None, reduction_k=2):
        super().__init__()
        resnet = models.resnet18(weights=None) # Using weights=None to avoid download
        self.cnn = nn.Sequential(*list(resnet.children())[:-2])
        cnn_out_channels = 512
        feature_map_size = image_size // 32
        patch_dim = cnn_out_channels * patch_size * patch_size
        self.to_patch_embedding = nn.Sequential(
            Rearrange(f"b c (h p1) (w p2) -> b (h w) (p1 p2 c)", p1=patch_size, p2=patch_size),
            nn.LayerNorm(patch_dim), nn.Linear(patch_dim, dim), nn.LayerNorm(dim),
        )
        num_patches = (feature_map_size // patch_size) ** 2
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))

        # --- MODIFIED: Select Reduction Module ---
        if reduction_type == 'conv':
            self.reduction = TokenReduction(dim, k=reduction_k)
            print(f"Initialized model with 'conv' reduction (k={reduction_k}).")
        elif reduction_type == 'wavelet':
            self.reduction = WaveletTokenReduction(dim, wave='haar', reduction_level=1)
            print("Initialized model with 'wavelet' reduction (L1).")
        elif reduction_type is None:
            self.reduction = nn.Identity()
            print("Initialized model with 'no' reduction.")
        else:
            raise ValueError(f"Unknown reduction_type: {reduction_type}")
        # --- End of Modification ---

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim)
        self.to_latent = nn.Identity()
        self.linear_head = nn.Linear(dim, num_classes)

    def forward(self, img):
        x = self.cnn(img)
        x = self.to_patch_embedding(x)
        b, n, _ = x.shape
        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=b)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, :(n + 1)]
        cls_token_out = x[:, :1]
        patch_tokens = x[:, 1:]
        
        reduced_patch_tokens = self.reduction(patch_tokens)
        
        # Re-cat [CLS] token with the (potentially reduced) patch tokens
        x = torch.cat((cls_token_out, reduced_patch_tokens), dim=1)
        
        # *** NOTE: This part is different from your original code ***
        # The original code's positional embedding might be mismatched
        # after reduction. A more robust way (not implemented here
        # to preserve FLOPs calc) would be to add pos_embedding *after* reduction.
        # But for a pure FLOPs comparison, we keep the original logic flow.
        
        x = self.transformer(x)
        cls_output = x[:, 0]
        x = self.to_latent(cls_output)
        return self.linear_head(x)

# -----------------------------------------------------------
# --- 2. MAIN COMPARISON & PLOTTING BLOCK
# -----------------------------------------------------------
if __name__ == '__main__':
    # Define the range of depths to test
    depths = [2, 4, 6, 8, 10, 12]
    
    # Lists to store the results
    flops_conv_reduction = []
    flops_wavelet_reduction = []
    flops_no_reduction = []

    # Define common model parameters
    input_shape = (1, 3, 224, 224)
    model_params = {
        'image_size': 224, 'patch_size': 1, 'num_classes': 100,
        'dim': 256, 'heads': 8, 'mlp_dim': 512,
    }

    print("Calculating FLOPs for different Transformer depths...")
    for depth in depths:
        print(f"--- Depth {depth} ---")
        
        # --- 1. Model with Convolutional Token Reduction ---
        model_conv = CNN_ViT(**model_params, depth=depth, reduction_type='conv', reduction_k=2)
        flops_c, _, _ = calculate_flops(model=model_conv, input_shape=input_shape, output_as_string=False)
        flops_conv_reduction.append(flops_c / 1e9) # Convert to GFLOPs
        
        # --- 2. Model with Wavelet Token Reduction ---
        model_wavelet = CNN_ViT(**model_params, depth=depth, reduction_type='wavelet')
        flops_w, _, _ = calculate_flops(model=model_wavelet, input_shape=input_shape, output_as_string=False)
        flops_wavelet_reduction.append(flops_w / 1e9) # Convert to GFLOPs
        
        # --- 3. Model without Token Reduction ---
        model_none = CNN_ViT(**model_params, depth=depth, reduction_type=None)
        flops_n, _, _ = calculate_flops(model=model_none, input_shape=input_shape, output_as_string=False)
        flops_no_reduction.append(flops_n / 1e9) # Convert to GFLOPs
        
        print(f"  > No Reduction:    {flops_no_reduction[-1]:.2f} GFLOPs")
        print(f"  > Conv Reduction:  {flops_conv_reduction[-1]:.2f} GFLOPs")
        print(f"  > Wavelet Reduction: {flops_wavelet_reduction[-1]:.2f} GFLOPs\n")


    # --- 3. PLOTTING THE RESULTS ---
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(12, 7))

    ax.plot(depths, flops_no_reduction, 'o-', label='Without Token Reduction (49 Tokens)', color='crimson', linewidth=2.5)
    ax.plot(depths, flops_wavelet_reduction, '^-', label='With Wavelet Reduction (16 Tokens)', color='forestgreen', linewidth=2)
    ax.plot(depths, flops_conv_reduction, 's-', label='With Conv. Reduction (9 Tokens)', color='royalblue', linewidth=2)

    # Adding labels and title
    ax.set_title('Computational Cost vs. Transformer Depth', fontsize=16, fontweight='bold')
    ax.set_xlabel('Number of Transformer Layers (Depth)', fontsize=12)
    ax.set_ylabel('GFLOPs (Giga Floating Point Operations)', fontsize=12)
    ax.legend(fontsize=11)
    ax.set_xticks(depths)
    
    # Improve layout and save the figure
    plt.tight_layout()
    plt.savefig('flops_vs_depth_comparison.png', dpi=300)
    
    print("\n✅ Plot saved as flops_vs_depth_comparison.png")