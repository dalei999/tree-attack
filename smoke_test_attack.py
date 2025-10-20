import torch
import torch.nn as nn

from test import FixedWatermarkAttackSSAH


class DummyEncoder(nn.Module):
    """A tiny encoder that outputs bit logits of length L from any HxW image."""
    def __init__(self, out_bits: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(32, out_bits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        h = self.pool(h).squeeze(-1).squeeze(-1)  # [B, 32]
        logits = self.fc(h)  # [B, L]
        return logits


def main():
    torch.manual_seed(0)
    device = 'cpu'  # CPU smoke test

    B, C, H, W = 2, 3, 64, 64
    L = 32

    images = torch.rand(B, C, H, W)
    keys = torch.randint(low=0, high=2, size=(B, L)).float()
    mask = None

    wm_encoder = DummyEncoder(out_bits=L)

    attacker = FixedWatermarkAttackSSAH(
        watermark_encoder=wm_encoder,
        num_iteration=5,
        learning_rate=0.01,
        device=torch.device(device),
        alpha=50.0,
        lambda_lf=0.0,
        lambda_perceptual=0.0,
        max_epsilon=8/255,
        eot_k=0,
    )

    adv_images = attacker(images, keys, mask)

    metrics = attacker.evaluate_attack(images, adv_images)
    print("\nSmoke test finished. Metrics:")
    for k, v in metrics.items():
        print(f"{k}: {v}")


if __name__ == '__main__':
    main()
