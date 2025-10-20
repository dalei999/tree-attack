import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import torch.optim as optim
from torchvision import transforms


# 导入DWT相关类（若不可用则退化为恒等变换）
try:
    from DWT import DWT_2D_tiny, IDWT_2D_tiny  # noqa: F401
    _HAS_DWT = True
except Exception:
    _HAS_DWT = False


def normalize_fn(dataset='imagenet'):
    """图像标准化函数"""
    if dataset == 'imagenet' or dataset == 'sd_generated':
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    else:
        normalize = transforms.Normalize(mean=[0.491, 0.482, 0.446], std=[0.202, 0.199, 0.201])
    return normalize


class _IdentityDWT(nn.Module):
    def forward(self, x):
        return x


class FixedWatermarkAttackSSAH(nn.Module):
    """
    修复版水印攻击SSAH + 稳健改进：
    - EOT（期望过随机轻增强）
    - 稳健水印损失（反标签BCE + margin + 不确定性KL）带温度退火
    - 频域保持（DWT若不可用自动退化为恒等）
    - TV 正则、L2、感知损失（可选VGG）
    """

    def __init__(self,
                 watermark_encoder: nn.Module,
                 num_iteration: int = 900,
                 learning_rate: float = 0.1,
                 device: torch.device = torch.device('cuda'),
                 m: float = 0.5,
                 alpha: float = 100.0,
                 lambda_lf: float = 1.0,
                 lambda_perceptual: float = 0.1,
                 wave: str = 'haar',
                 max_epsilon: float = 32 / 255,
                 eot_k: int = 0,  # 默认关闭EOT，设置为2~4可开启
                 use_perceptual: bool = True,
        super(FixedWatermarkAttackSSAH, self).__init__()

        self.watermark_encoder = watermark_encoder.to(device)
        self.device = device
        self.lr = learning_rate
        self.num_iteration = num_iteration
        self.m = m
        self.alpha = alpha
        self.lambda_lf = lambda_lf
        self.lambda_perceptual = lambda_perceptual
        self.max_epsilon = max_epsilon
        self.eot_k = eot_k

        self._use_perceptual = use_perceptual
        for param in self.watermark_encoder.parameters():
            param.requires_grad = False
        self.watermark_encoder.eval()

        # 多GPU支持
        if torch.cuda.is_available() and torch.cuda.device_count() > 1:
            self.watermark_encoder = nn.DataParallel(self.watermark_encoder)

        # 图像标准化
        self.normalize_fn = normalize_fn('sd_generated')

        # 小波变换（不可用则恒等）
        if _HAS_DWT:
            try:
                self.DWT = DWT_2D_tiny(wavename=wave)
                self.IDWT = IDWT_2D_tiny(wavename=wave)
            except Exception:
                self.DWT = _IdentityDWT()
                self.IDWT = _IdentityDWT()
        else:
            self.DWT = _IdentityDWT()
            self.IDWT = _IdentityDWT()

        # 感知损失
        self.setup_perceptual_loss()
        # 感知损失（可选）
        if self._use_perceptual:
            self.setup_perceptual_loss()
        else:
            self.perceptual_net = None
        try:
        print(f"Params: lr={learning_rate}, alpha={alpha}, lambda_lf={lambda_lf}, epsilon={max_epsilon}, eot_k={eot_k}, use_perceptual={use_perceptual}")
            from torchvision.models import vgg16, VGG16_Weights  # type: ignore
            weights = getattr(VGG16_Weights, 'IMAGENET1K_FEATURES', None)
            if weights is None:
                vgg = vgg16(pretrained=True).features[:16]
            else:
                vgg = vgg16(weights=weights).features[:16]
            vgg = vgg.to(self.device)
            for p in vgg.parameters():
                p.requires_grad = False
            vgg.eval()
            self.perceptual_net = vgg
            print("VGG perceptual loaded")
        except Exception as e:
            print(f"VGG disabled: {e}")
            self.perceptual_net = None

    # ---------------------- Helpers ----------------------
    def encode_logits(self, images: torch.Tensor) -> torch.Tensor:
        """统一的编码器前处理 + 调用，兼容 DataParallel/tuple 输出。"""
        x = torch.clamp(images, 0.0, 1.0)
        x = self.normalize_fn(x)
        out = self.watermark_encoder(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        return out

    def bit_acc(self, logits: torch.Tensor, keys: torch.Tensor) -> float:
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()
        acc = (preds == keys.float()).float().mean().item()
        return acc

    def lpips_like(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """简化的感知距离：若有VGG用VGG特征L1，否则退化为像素L1。"""
        if self.perceptual_net is not None:
            x_n = self.normalize_fn(torch.clamp(x, 0, 1))
            y_n = self.normalize_fn(torch.clamp(y, 0, 1))
            fx = self.perceptual_net(x_n)
            with torch.no_grad():
                fy = self.perceptual_net(y_n)
            return F.l1_loss(fx, fy, reduction='mean')
        return F.l1_loss(x, y, reduction='mean')

    def eot_augment(self, images: torch.Tensor, k: int) -> list:
        """轻量EOT：随机缩放插值 + 亮度对比度调节，保持可微。"""
        if k <= 0:
            return [images]
        outs = []
        B, C, H, W = images.shape
        for _ in range(k):
            # 随机缩放 0.95~1.05，并恢复到 HxW
            scale = (0.95 + 0.1 * torch.rand(1, device=images.device)).item()
            nh, nw = max(4, int(H * scale)), max(4, int(W * scale))
            z = F.interpolate(images, size=(nh, nw), mode='bilinear', align_corners=False)
            # 中心裁剪或pad到原大小
            if nh >= H and nw >= W:
                top = (nh - H) // 2
                left = (nw - W) // 2
                z = z[:, :, top:top + H, left:left + W]
            else:
                pad_h = max(0, H - nh)
                pad_w = max(0, W - nw)
                z = F.pad(z, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2), mode='reflect')
                z = z[:, :, :H, :W]
            # 亮度/对比度：z*alpha + beta
            alpha = 0.9 + 0.2 * torch.rand(1, device=images.device).item()
            beta = (-0.05 + 0.1 * torch.rand(1, device=images.device).item())
            z = torch.clamp(z * alpha + beta, 0.0, 1.0)
            outs.append(z)
        return outs

    # ---------------------- Losses ----------------------
    def calculate_watermark_loss(self, logits: torch.Tensor, keys: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
        """
        稳健水印损失：
        - 反标签 BCE
        - margin（基于 logit 与 key 的符号）
        - 不确定性 KL 与 0.5
        """
        keys = keys.float()
        logits_t = logits / tau
        probs = torch.sigmoid(logits_t)
        bce_flip = F.binary_cross_entropy(probs, 1 - keys, reduction='mean')
        margin = -torch.mean((2 * keys - 1) * logits_t)
        # KL 与 0.5： p*log(2p) + (1-p)*log(2(1-p))
        eps = 1e-8
        kl_05 = (probs * torch.log(2 * probs + eps) + (1 - probs) * torch.log(2 * (1 - probs) + eps)).mean()
        # 组合
        return bce_flip + 0.3 * margin + 0.5 * kl_05

    def calculate_perceptual_loss(self, adv_images: torch.Tensor, original_images: torch.Tensor) -> torch.Tensor:
        """计算感知损失（VGG L2），无则返回0。"""
        if self.perceptual_net is None:
            return torch.tensor(0.0, device=self.device)
        adv_norm = self.normalize_fn(torch.clamp(adv_images, 0, 1))
        orig_norm = self.normalize_fn(torch.clamp(original_images, 0, 1))
        adv_features = self.perceptual_net(adv_norm)
        with torch.no_grad():
            orig_features = self.perceptual_net(orig_norm)
        return F.mse_loss(adv_features, orig_features, reduction='mean')

    def project_perturbation(self, perturbation: torch.Tensor) -> torch.Tensor:
        """将扰动投影到L∞球内"""
        return torch.clamp(perturbation, -self.max_epsilon, self.max_epsilon)

    def forward(self, inputs: torch.Tensor, keys, mask) -> torch.Tensor:
        """
        生成对抗样本
        """
        inputs = inputs.to(self.device)
        keys = keys.to(self.device)
        batch_size = inputs.shape[0]
        print(f"Start attack: batch={batch_size}, img={tuple(inputs.shape)}")

        # 验证输入范围
        if inputs.min() < 0 or inputs.max() > 1:
            print(f"Input out of [0,1]: [{inputs.min():.3f}, {inputs.max():.3f}] -> clamp")
            inputs = torch.clamp(inputs, 0, 1)

        # 低频参考
        try:
            inputs_ll = self.DWT(inputs)
            inputs_ll_reconstructed = self.IDWT(inputs_ll)
        except Exception as e:
            print(f"DWT failed: {e}, fallback identity")
            inputs_ll_reconstructed = inputs.clone()

        # 处理mask
        if mask is None:
            mask = torch.ones_like(inputs[:, :1, :, :], device=self.device)
        else:
            mask = (mask > 0.5).float()
            if mask.shape[1] != 1:
                mask = mask.mean(dim=1, keepdim=True)
            mask = mask.to(self.device)

        # 初始化
        eps = 1e-6
        init_noise = torch.randn_like(inputs) * 0.002
        init_noise = init_noise * mask
        init_adv = torch.clamp(inputs + init_noise, 0, 1)

        modifier_base = torch.arctanh((init_adv * 2 - 1) * (1 - eps))
        modifier_init = torch.arctanh((inputs * 2 - 1) * (1 - eps))
        modifier = modifier_base * mask + modifier_init * (1 - mask)
        modifier = Variable(modifier, requires_grad=True)

        optimizer = optim.AdamW([modifier], lr=self.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.num_iteration, eta_min=self.lr * 0.1)

        lowfre_loss_fn = nn.SmoothL1Loss(reduction='mean')

        best_adv = None
        best_score = float('inf')

        for step in range(self.num_iteration):
            optimizer.zero_grad()

            # tanh 空间生成
            adv_images = 0.5 * (torch.tanh(modifier) + 1)
            adv_images = torch.clamp(adv_images, 0, 1)

            # 温度退火（从2->1）
            tau = 1.0 + (2.0 - 1.0) * max(0.0, (self.num_iteration - 1 - step) / max(1, self.num_iteration - 1))

            # EOT 水印损失
            logits_list = []
            for z in self.eot_augment(adv_images, self.eot_k):
                logits_list.append(self.encode_logits(z))
            logits_avg = torch.stack(logits_list).mean(dim=0)
            wm_loss = self.calculate_watermark_loss(logits_avg, keys, tau=tau)

            # 低频保持
            try:
                adv_ll = self.DWT(adv_images)
                adv_ll_reconstructed = self.IDWT(adv_ll)
                lowfre_loss = lowfre_loss_fn(adv_ll_reconstructed, inputs_ll_reconstructed)
            except Exception:
                lowfre_loss = lowfre_loss_fn(adv_images, inputs)

            # 感知与正则
            perceptual_loss = self.calculate_perceptual_loss(adv_images, inputs)
            l2_loss = torch.mean((adv_images - inputs) ** 2)
            tv_loss = (
                torch.mean(torch.abs(adv_images[:, :, 1:, :] - adv_images[:, :, :-1, :])) +
                torch.mean(torch.abs(adv_images[:, :, :, 1:] - adv_images[:, :, :, :-1]))
            )

            total_loss = (
                -self.alpha * wm_loss +
                self.lambda_lf * lowfre_loss +
                self.lambda_perceptual * perceptual_loss +
                0.01 * l2_loss +
                0.001 * tv_loss
            )

            if torch.isnan(total_loss) or torch.isinf(total_loss):
                print(f"NaN/Inf at step {step}, break")
                break

            total_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_([modifier], max_norm=2.0)
            optimizer.step()
            scheduler.step()

            # L∞ 投影
            with torch.no_grad():
                adv_images_new = 0.5 * (torch.tanh(modifier) + 1)
                perturbation = adv_images_new - inputs
                perturbation = self.project_perturbation(perturbation)
                adv_images_projected = torch.clamp(inputs + perturbation, 0, 1)
                modifier.data = torch.arctanh((adv_images_projected * 2 - 1) * (1 - eps))

                # 记录最佳（按 wm_loss）
                current = wm_loss.item() if torch.is_tensor(wm_loss) else float(wm_loss)
                if current < best_score:
                    best_score = current
                    best_adv = adv_images_projected.clone()

                # 早停：bit_acc < 0.5（在EOT平均上评估）
                with torch.no_grad():
                    eval_logits = logits_avg  # 已是EOT平均
                    acc = self.bit_acc(eval_logits, keys)
                    print(f"step {step:03d} | total {total_loss.item():.4f} | wm {wm_loss.item():.4f} | acc {acc:.3f} | grad {float(grad_norm):.3f}")
                    if acc < 0.5:
                        print("Early stop: bit_acc < 0.5")
                        best_adv = adv_images_projected.clone()
                        break

        # 输出最佳
        if best_adv is None:
            best_adv = torch.clamp(0.5 * (torch.tanh(modifier.detach()) + 1), 0, 1)
        return best_adv

    def evaluate_attack(self, original_images: torch.Tensor, adv_images: torch.Tensor) -> dict:
        """评估攻击效果"""
        with torch.no_grad():
            orig_features = self.encode_logits(original_images)
            adv_features = self.encode_logits(adv_images)

            mse_distance = F.mse_loss(orig_features, adv_features, reduction='mean').item()
            l1_distance = F.l1_loss(orig_features, adv_features, reduction='mean').item()

            orig_flat = F.normalize(orig_features.flatten(1), p=2, dim=1)
            adv_flat = F.normalize(adv_features.flatten(1), p=2, dim=1)
            cosine_sim = F.cosine_similarity(orig_flat, adv_flat, dim=1).mean().item()

            mse_img = F.mse_loss(original_images, adv_images, reduction='mean')
            psnr = 20 * torch.log10(1.0 / torch.sqrt(mse_img + 1e-12))

            perturbation = adv_images - original_images
            l_inf_dist = torch.max(torch.abs(perturbation)).item()
            l2_dist = torch.sqrt(torch.mean(perturbation ** 2)).item()
            perturbation_std = torch.std(perturbation).item()

            # 估计 bit_acc
            bit_acc_val = self.bit_acc(adv_features, torch.sigmoid(orig_features).round())

            results = {
                'mse_feature_distance': mse_distance,
                'l1_feature_distance': l1_distance,
                'cosine_similarity': cosine_sim,
                'psnr': psnr.item(),
                'l_inf_distance': l_inf_dist,
                'l2_distance': l2_dist,
                'perturbation_std': perturbation_std,
                'bit_acc_est': bit_acc_val,
                'attack_success': bit_acc_val < 0.5
            }
            return results


def test_attack_with_debug(watermark_encoder, images, keys, mask, device='cuda'):
    """
    调试版本的攻击测试函数
    """
    print("Start debug attack test ...")

    attacker = FixedWatermarkAttackSSAH(
        watermark_encoder=watermark_encoder,
        num_iteration=600,
        learning_rate=0.01,
        device=torch.device(device),
        m=0.5,
        alpha=300.0,
        lambda_lf=0.01,
        lambda_perceptual=0.01,
        max_epsilon=16 / 255,
        eot_k=2,
    )

    print("Running attack ...")
    adv_images = attacker(images, keys, mask)

    print("Evaluate ...")
    metrics = attacker.evaluate_attack(images, adv_images)

    print("\n" + "=" * 50)
    print("Attack report:")
    print("=" * 50)
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:25}: {value:.8f}")
        else:
            print(f"{key:25}: {value}")

    return adv_images, metrics
