"""
U-Net Architecture for PCB Thermal Prediction (Version 2)

Image-to-image model for thermal analysis:
Input: [B, 2, 256, 256] - copper_map and power_map
Output: [B, 1, 256, 256] - predicted temperature distribution

This replaces the feature-based approach with a convolutional neural network
that can capture spatial thermal patterns and heat spreading.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """
    Double convolution block with batch normalization
    Standard building block for U-Net
    """
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.conv(x)


class EncoderBlock(nn.Module):
    """
    Encoder: ConvBlock followed by MaxPooling
    """
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        self.conv = ConvBlock(in_channels, out_channels, dropout)
        self.pool = nn.MaxPool2d(2, 2)
    
    def forward(self, x):
        skip = self.conv(x)
        down = self.pool(skip)
        return down, skip


class DecoderBlock(nn.Module):
    """
    Decoder: Upsampling followed by ConvBlock with skip connection
    """
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, in_channels // 2, 
                                          kernel_size=2, stride=2)
        self.conv = ConvBlock(in_channels, out_channels, dropout)
    
    def forward(self, x, skip):
        x = self.upsample(x)
        
        # Handle size mismatches (pad if needed)
        if x.shape != skip.shape:
            diff_h = skip.shape[2] - x.shape[2]
            diff_w = skip.shape[3] - x.shape[3]
            x = F.pad(x, [diff_w // 2, diff_w - diff_w // 2,
                         diff_h // 2, diff_h - diff_h // 2])
        
        # Concatenate skip connection
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class RunawayNetV2(nn.Module):
    """
    U-Net for PCB thermal prediction
    
    Architecture:
        Input: [B, 2, 256, 256] channels: [copper_map, power_map]
        
        Encoder path (downsampling with skip connections):
        - enc1: 2 → 64   (256x256)
        - enc2: 64 → 128 (128x128)
        - enc3: 128 → 256 (64x64)
        - enc4: 256 → 512 (32x32)
        
        Bottleneck:
        - 512 → 1024 (16x16)
        
        Decoder path (upsampling with skip connections):
        - dec4: 1024 → 512 (32x32)
        - dec3: 512 → 256 (64x64)
        - dec2: 256 → 128 (128x128)
        - dec1: 128 → 64 (256x256)
        
        Output: [B, 1, 256, 256] predicted temperature (°C)
    
    Total parameters: ~31M (reasonable for Colab GPU)
    """
    
    def __init__(self, dropout=0.1):
        super().__init__()
        
        # Encoder (downsampling path)
        self.enc1 = EncoderBlock(2, 64, dropout=dropout)      # 256 → 128
        self.enc2 = EncoderBlock(64, 128, dropout=dropout)    # 128 → 64
        self.enc3 = EncoderBlock(128, 256, dropout=dropout)   # 64 → 32
        self.enc4 = EncoderBlock(256, 512, dropout=dropout)   # 32 → 16
        
        # Bottleneck
        self.bottleneck = ConvBlock(512, 1024, dropout=dropout)
        
        # Decoder (upsampling path)
        self.dec4 = DecoderBlock(1024, 512, dropout=dropout)  # 16 → 32
        self.dec3 = DecoderBlock(512, 256, dropout=dropout)   # 32 → 64
        self.dec2 = DecoderBlock(256, 128, dropout=dropout)   # 64 → 128
        self.dec1 = DecoderBlock(128, 64, dropout=dropout)    # 128 → 256
        
        # Output layer
        self.output = nn.Conv2d(64, 1, kernel_size=1)
        
        # Initialize weights
        self._initialize_weights()
    
    def forward(self, x):
        """
        Args:
            x: [B, 2, 256, 256] tensor with channels [copper_map, power_map]
        
        Returns:
            [B, 1, 256, 256] predicted temperature map
        """
        # Encoder path with skip connections
        x1, skip1 = self.enc1(x)      # 256 → 128, skip: 64@256x256
        x2, skip2 = self.enc2(x1)     # 128 → 64,  skip: 128@128x128
        x3, skip3 = self.enc3(x2)     # 64 → 32,   skip: 256@64x64
        x4, skip4 = self.enc4(x3)     # 32 → 16,   skip: 512@32x32
        
        # Bottleneck
        x5 = self.bottleneck(x4)      # 1024@16x16
        
        # Decoder path with skip connections
        x = self.dec4(x5, skip4)      # 16 → 32, with skip4
        x = self.dec3(x, skip3)       # 32 → 64, with skip3
        x = self.dec2(x, skip2)       # 64 → 128, with skip2
        x = self.dec1(x, skip1)       # 128 → 256, with skip1
        
        # Output temperature map
        temp = self.output(x)         # [B, 1, 256, 256]
        
        # Apply sigmoid to keep temperatures in reasonable range
        # Assume ambient = 25°C, max = 200°C
        # Output: [25, 200]°C
        temp = torch.sigmoid(temp) * 175 + 25
        
        return temp
    
    def _initialize_weights(self):
        """Initialize weights using He initialization"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def count_parameters(self):
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class RunawayNetV2Lite(nn.Module):
    """
    Lightweight version of U-Net for faster training/inference
    Fewer channels, suitable for quick prototyping
    
    Total parameters: ~7M
    """
    
    def __init__(self, dropout=0.1):
        super().__init__()
        
        # Encoder (reduced channels)
        self.enc1 = EncoderBlock(2, 32, dropout=dropout)
        self.enc2 = EncoderBlock(32, 64, dropout=dropout)
        self.enc3 = EncoderBlock(64, 128, dropout=dropout)
        self.enc4 = EncoderBlock(128, 256, dropout=dropout)
        
        # Bottleneck
        self.bottleneck = ConvBlock(256, 512, dropout=dropout)
        
        # Decoder
        self.dec4 = DecoderBlock(512, 256, dropout=dropout)
        self.dec3 = DecoderBlock(256, 128, dropout=dropout)
        self.dec2 = DecoderBlock(128, 64, dropout=dropout)
        self.dec1 = DecoderBlock(64, 32, dropout=dropout)
        
        # Output
        self.output = nn.Conv2d(32, 1, kernel_size=1)
        
        self._initialize_weights()
    
    def forward(self, x):
        # Encoder
        x1, skip1 = self.enc1(x)
        x2, skip2 = self.enc2(x1)
        x3, skip3 = self.enc3(x2)
        x4, skip4 = self.enc4(x3)
        
        # Bottleneck
        x5 = self.bottleneck(x4)
        
        # Decoder
        x = self.dec4(x5, skip4)
        x = self.dec3(x, skip3)
        x = self.dec2(x, skip2)
        x = self.dec1(x, skip1)
        
        # Output
        temp = self.output(x)
        temp = torch.sigmoid(temp) * 175 + 25  # [25, 200]°C
        
        return temp
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def test_model():
    """Test model architecture and output shapes"""
    print("=" * 60)
    print("Testing U-Net Architecture")
    print("=" * 60)
    
    # Test full model
    print("\n[1] RunawayNetV2 (Full)")
    model = RunawayNetV2()
    print(f"Parameters: {model.count_parameters():,}")
    
    # Create dummy input
    batch_size = 2
    copper_map = torch.rand(batch_size, 1, 256, 256)
    power_map = torch.rand(batch_size, 1, 256, 256)
    input_tensor = torch.cat([copper_map, power_map], dim=1)  # [B, 2, 256, 256]
    
    print(f"Input shape: {input_tensor.shape}")
    
    # Forward pass
    with torch.no_grad():
        output = model(input_tensor)
    
    print(f"Output shape: {output.shape}")
    print(f"Temperature range: {output.min():.1f}°C to {output.max():.1f}°C")
    print(f"Mean temperature: {output.mean():.1f}°C")
    
    # Test lite model
    print("\n[2] RunawayNetV2Lite (Lightweight)")
    model_lite = RunawayNetV2Lite()
    print(f"Parameters: {model_lite.count_parameters():,}")
    
    with torch.no_grad():
        output_lite = model_lite(input_tensor)
    
    print(f"Output shape: {output_lite.shape}")
    print(f"Temperature range: {output_lite.min():.1f}°C to {output_lite.max():.1f}°C")
    
    # Memory footprint
    print("\n[3] Memory Footprint")
    print(f"Full model: ~{model.count_parameters() * 4 / 1e6:.1f} MB (FP32)")
    print(f"Lite model: ~{model_lite.count_parameters() * 4 / 1e6:.1f} MB (FP32)")
    
    print("\n" + "=" * 60)
    print("✓ Architecture test passed!")
    print("=" * 60)


if __name__ == "__main__":
    test_model()
