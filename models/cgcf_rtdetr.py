import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════════════
#  通用工具层
# ═══════════════════════════════════════════════════════════════════════════

def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class MLP(nn.Module):
    def __init__(self, channels, hidden_channels=None, out_channels=None, drop_rate=0.0):
        super().__init__()
        hidden_channels = hidden_channels or channels
        out_channels = out_channels or channels

        self.norm = nn.BatchNorm2d(channels, eps=1e-5)
        self.conv1 = nn.Conv2d(channels, hidden_channels, 3, 1, 1, bias=False)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop_rate)
        self.conv2 = nn.Conv2d(hidden_channels, out_channels, 3, 1, 1, bias=False)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.norm(x)
        x = self.conv1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.conv2(x)
        x = self.drop(x)
        return x


def _valid_gn_groups(channels: int, gn_groups: int) -> int:
    gn_groups = min(gn_groups, channels)
    while gn_groups > 1 and channels % gn_groups != 0:
        gn_groups -= 1
    return gn_groups


# ═══════════════════════════════════════════════════════════════════════════
#  ★ NEW: CrossScaleAttention — 轻量跨尺度特征交互
# ═══════════════════════════════════════════════════════════════════════════

class CrossScaleAttention(nn.Module):
    """
    轻量跨尺度特征交互模块（两流设计）

    Stream A - 全局上下文流 (Scale Context)
        对每个 scale 做 GAP 得到 scale token → 3 个 token 之间做 self-attention
        → 让每个 scale 感知其他 scale 的全局语义信息
        → 通过 channel modulation 注入回各自特征

    Stream B - 空间细节流 (Spatial Detail)
        Top-down:  P5 → upsample → add to P4 → upsample → add to P3
        Bottom-up: P3 → downsample → add to P4 → downsample → add to P5
        → 双向空间信息传递，只用 1×1 conv（比 RepC3 轻 10×+）

    两流均有 gamma 残差保护（初始=0，恒等映射）。

    参数量对比:
        标准 FPN+PAN (6× RepC3): ~4.5M
        本模块:                   ~0.5M  (轻 9×)
    """

    def __init__(
        self,
        channels=256,
        num_scales=3,
        num_heads=4,
        use_spatial=True,
        bidirectional=True,
        gamma_init=1e-3,            # ★ v2: 可配置
    ):
        super().__init__()
        self.channels = channels
        self.num_scales = num_scales
        self.num_heads = num_heads
        self.use_spatial = use_spatial
        self.bidirectional = bidirectional
        self.head_dim = channels // num_heads

        # ─── Stream A: Scale Context Attention ───
        self.scale_q = nn.Linear(channels, channels, bias=False)
        self.scale_k = nn.Linear(channels, channels, bias=False)
        self.scale_v = nn.Linear(channels, channels, bias=False)
        self.scale_out = nn.Sequential(
            nn.Linear(channels, channels, bias=False),
            nn.LayerNorm(channels),
        )
        self.gamma_ctx = nn.Parameter(torch.full((1,), gamma_init))

        # ─── Stream B: Spatial Detail ───
        if use_spatial:
            # Top-down: num_scales - 1 个投影
            self.td_projs = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(channels, channels, 1, bias=False),
                    nn.BatchNorm2d(channels),
                )
                for _ in range(num_scales - 1)
            ])
            self.gamma_td = nn.Parameter(torch.full((1,), gamma_init))

            # Bottom-up（可选）
            if bidirectional:
                self.bu_projs = nn.ModuleList([
                    nn.Sequential(
                        nn.Conv2d(channels, channels, 1, bias=False),
                        nn.BatchNorm2d(channels),
                    )
                    for _ in range(num_scales - 1)
                ])
                self.gamma_bu = nn.Parameter(torch.full((1,), gamma_init))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _scale_context_attention(self, feats):
        """Stream A: 全局跨尺度上下文注意力"""
        B = feats[0].shape[0]

        # 提取 scale tokens: [B, num_scales, C]
        tokens = torch.stack([f.mean(dim=[2, 3]) for f in feats], dim=1)

        # Multi-head self-attention among scale tokens
        q = self.scale_q(tokens).view(B, self.num_scales, self.num_heads, self.head_dim)
        k = self.scale_k(tokens).view(B, self.num_scales, self.num_heads, self.head_dim)
        v = self.scale_v(tokens).view(B, self.num_scales, self.num_heads, self.head_dim)

        # [B, num_heads, num_scales, head_dim]
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = F.softmax(attn, dim=-1)  # [B, num_heads, 3, 3]
        ctx = torch.matmul(attn, v)     # [B, num_heads, 3, head_dim]

        # 合并 heads
        ctx = ctx.permute(0, 2, 1, 3).reshape(B, self.num_scales, self.channels)
        ctx = self.scale_out(ctx)  # [B, num_scales, C]

        # 注入回各个 scale
        outs = []
        for i, f in enumerate(feats):
            ctx_i = ctx[:, i, :].unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
            outs.append(f + self.gamma_ctx * ctx_i)

        return outs

    def _spatial_top_down(self, feats):
        """Stream B top-down: 高层语义 → 低层"""
        outs = list(feats)
        for i in range(self.num_scales - 2, -1, -1):
            higher = self.td_projs[i](outs[i + 1])
            higher_up = F.interpolate(higher, size=outs[i].shape[2:], mode="nearest")
            outs[i] = outs[i] + self.gamma_td * higher_up
        return outs

    def _spatial_bottom_up(self, feats):
        """Stream B bottom-up: 低层细节 → 高层"""
        outs = list(feats)
        for i in range(1, self.num_scales):
            lower = self.bu_projs[i - 1](outs[i - 1])
            lower_down = F.adaptive_avg_pool2d(lower, output_size=outs[i].shape[2:])
            outs[i] = outs[i] + self.gamma_bu * lower_down
        return outs

    def forward(self, feats):
        """
        feats: [P3, P4, P5]，从大到小排列
        返回: [P3', P4', P5']
        """
        # Stream A: 全局上下文
        outs = self._scale_context_attention(feats)

        # Stream B: 空间细节
        if self.use_spatial:
            outs = self._spatial_top_down(outs)
            if self.bidirectional:
                outs = self._spatial_bottom_up(outs)

        return outs


# ═══════════════════════════════════════════════════════════════════════════
#  CFBlock — 卷积注意力 + MLP（✅ FIX: 初始化 + 归一化修复）
# ═══════════════════════════════════════════════════════════════════════════

class ConvolutionalAttention(nn.Module):
    def __init__(self, channels, inter_channels=64, num_heads=8):
        super().__init__()
        inter_channels = max(num_heads, int(math.ceil(inter_channels / num_heads)) * num_heads)
        assert inter_channels % num_heads == 0, "inter_channels must be divisible by num_heads"

        self.channels = channels
        self.inter_channels = inter_channels
        self.num_heads = num_heads
        self.norm = nn.BatchNorm2d(channels, eps=1e-5)

        self.kv_h = nn.Parameter(torch.zeros(inter_channels, channels, 7, 1))
        self.kv_w = nn.Parameter(torch.zeros(inter_channels, channels, 1, 7))

        # ✅ FIX-P2: std 0.001→0.02（配合 gamma=1e-6 仍然安全）
        # 原始 std=0.001 太小，与 gamma=1e-6 双重抑制导致模块前期几乎不参与学习
        nn.init.trunc_normal_(self.kv_h, std=0.02)
        nn.init.trunc_normal_(self.kv_w, std=0.02)

        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _act_dn(self, x):
        b, c, h, w = x.shape
        x = x.reshape(b, self.num_heads, self.inter_channels // self.num_heads, -1)
        # ✅ FIX-P2: 移除冗余的 L1 归一化，只保留 softmax
        # 原代码: softmax(dim=3) + / sum(dim=2)，双归一化压缩表征能力
        x = F.softmax(x, dim=3)
        x = x.reshape(b, self.inter_channels, h, w)
        return x

    def forward(self, x):
        x = self.norm(x)

        x_h = F.conv2d(x, self.kv_h, stride=1, padding=(3, 0))
        x_h = self._act_dn(x_h)
        x_h = F.conv2d(x_h, self.kv_h.transpose(1, 0), stride=1, padding=(3, 0))

        x_w = F.conv2d(x, self.kv_w, stride=1, padding=(0, 3))
        x_w = self._act_dn(x_w)
        x_w = F.conv2d(x_w, self.kv_w.transpose(1, 0), stride=1, padding=(0, 3))

        return x_h + x_w


class CFBlock(nn.Module):
    """
    RT-DETR friendly CFBlock:
    - 纯 PyTorch
    - 残差稳定
    - layer scale 让初始更接近 identity
    """
    def __init__(
        self,
        channels,
        num_heads=8,
        inter_channels=64,
        mlp_ratio=1.0,
        drop_rate=0.0,
        drop_path_rate=0.0,
        gamma_init=1e-3,            # ★ v2
    ):
        super().__init__()
        hidden_channels = int(channels * mlp_ratio)

        self.attn = ConvolutionalAttention(
            channels=channels,
            inter_channels=inter_channels,
            num_heads=num_heads,
        )
        self.mlp = MLP(
            channels=channels,
            hidden_channels=hidden_channels,
            out_channels=channels,
            drop_rate=drop_rate,
        )
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

        # 初始几乎恒等映射，更适合插入现有 RT-DETR
        self.gamma1 = nn.Parameter(gamma_init * torch.ones(1, channels, 1, 1))
        self.gamma2 = nn.Parameter(gamma_init * torch.ones(1, channels, 1, 1))

    def forward(self, x):
        x = x + self.drop_path(self.gamma1 * self.attn(x))
        x = x + self.drop_path(self.gamma2 * self.mlp(x))
        return x


# ═══════════════════════════════════════════════════════════════════════════
#  ELA — Efficient Local Attention（✅ FIX-P0: 加残差保护）
# ═══════════════════════════════════════════════════════════════════════════

class ELA(nn.Module):
    """
    Efficient Local Attention (with residual fix)
    input : [B, C, H, W]
    output: [B, C, H, W]

    ✅ FIX-P0 说明:
    原代码 return x * a_h * a_w:
      - sigmoid 初始输出 ≈ 0.5, 所以 x * 0.5 * 0.5 = 0.25x，特征衰减 4 倍
      - 无残差连接，如果 attention 权重趋近 0 则特征完全丢失
    修复: 加 self.gamma（初始=0）+ 残差连接，初始 = 恒等映射
    """
    VARIANTS = {
        "T": {"k": 5, "group_mode": "dw", "gn_groups": 32},
        "B": {"k": 7, "group_mode": "dw", "gn_groups": 16},
        "S": {"k": 5, "group_mode": "g8", "gn_groups": 16},
        "L": {"k": 7, "group_mode": "g8", "gn_groups": 16},
    }

    def __init__(self, channels: int, variant: str = "B", share_hw: bool = True, gamma_init: float = 1e-3):
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"variant must be one of {list(self.VARIANTS.keys())}, got {variant}")

        cfg = self.VARIANTS[variant]
        k = cfg["k"]
        pad = k // 2

        if cfg["group_mode"] == "dw":
            conv_groups = channels
        else:
            conv_groups = max(1, channels // 8)

        if channels % conv_groups != 0:
            conv_groups = 1

        gn_groups = _valid_gn_groups(channels, cfg["gn_groups"])

        self.share_hw = share_hw

        self.conv_h = nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=k,
            padding=pad,
            groups=conv_groups,
            bias=False,
        )
        self.gn_h = nn.GroupNorm(gn_groups, channels)

        if share_hw:
            self.conv_w = None
            self.gn_w = None
        else:
            self.conv_w = nn.Conv1d(
                in_channels=channels,
                out_channels=channels,
                kernel_size=k,
                padding=pad,
                groups=conv_groups,
                bias=False,
            )
            self.gn_w = nn.GroupNorm(gn_groups, channels)

        self.act = nn.Sigmoid()

        # ★ v2: gamma_init 可配置，默认 1e-3（加速分支学习）
        self.gamma = nn.Parameter(torch.full((1,), gamma_init))

    def forward(self, x):
        identity = x  # ✅ FIX-P0: 保存残差

        # strip pooling
        x_h = x.mean(dim=3)  # [B, C, H]
        x_w = x.mean(dim=2)  # [B, C, W]

        # height attention
        a_h = self.act(self.gn_h(self.conv_h(x_h))).unsqueeze(-1)  # [B, C, H, 1]

        # width attention
        conv_w = self.conv_h if self.conv_w is None else self.conv_w
        gn_w = self.gn_h if self.gn_w is None else self.gn_w
        a_w = self.act(gn_w(conv_w(x_w))).unsqueeze(-2)  # [B, C, 1, W]

        # ✅ FIX-P0: 残差 + learnable gamma
        # 初始: gamma=0 → return identity (完美恒等)
        # 训练中: gamma 逐渐增大，ELA 注意力逐渐生效
        # 数学: identity + gamma * (x * a_h * a_w - identity)
        #      = (1 - gamma) * identity + gamma * (x * a_h * a_w)
        # gamma-safe: 兼容旧版无 gamma 的权重
        enhanced = x * a_h * a_w
        if hasattr(self, "gamma"):
            return identity + self.gamma * (enhanced - identity)
        else:
            return enhanced


# ═══════════════════════════════════════════════════════════════════════════
#  SEBlock — Per-Scale Squeeze-and-Excitation (★ TVC rebuttal: SE-preD)
# ═══════════════════════════════════════════════════════════════════════════

class SEBlock(nn.Module):
    """
    Per-Scale Squeeze-and-Excitation Block

    Standard SE with gamma-scaled residual for safe insertion at pre-decoder.
    Strictly per-scale: NO cross-layer concat, NO shared attention across scales.

    This is the controlled baseline for answering:
    "Is CF simply an SE-style channel attention placed before the decoder?"

    z = GAP(x)
    s = σ(W₂ · δ(W₁ · z))
    x̂ = x + γ · (x ⊙ s − x)

    where:
    - W₁: C → C//reduction
    - W₂: C//reduction → C
    - δ: ReLU, σ: Sigmoid
    - γ: learnable scalar, init ≈ 0 (identity at start)
    """
    def __init__(self, channels: int, reduction: int = 16, gamma_init: float = 1e-3):
        super().__init__()
        reduced = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, channels, 1, bias=False),
            nn.Sigmoid(),
        )
        self.gamma = nn.Parameter(torch.full((1,), gamma_init))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        identity = x
        s = self.fc(x)  # [B, C, 1, 1]
        enhanced = x * s
        return identity + self.gamma * (enhanced - identity)


# ═══════════════════════════════════════════════════════════════════════════
#  CoordGate — 坐标门控注意力（✅ FIX-P1: 缓存坐标）
# ═══════════════════════════════════════════════════════════════════════════

class CoordGate(nn.Module):
    """
    RT-DETR friendly CoordGate (with position caching):
    - 动态坐标生成，不依赖固定 size
    - sigmoid 门控
    - 带残差 + gamma，初始接近 identity
    - ✅ FIX-P1: 缓存坐标避免重复计算
    """
    def __init__(
        self,
        channels,
        hidden_channels=None,
        gate_act="sigmoid",
        residual=True,
        use_norm=True,
        gamma_init=1e-3,            # ★ v2
    ):
        super().__init__()
        hidden_channels = hidden_channels or channels

        self.gate_act = gate_act
        self.residual = residual

        self.norm = nn.BatchNorm2d(channels, eps=1e-5) if use_norm else nn.Identity()
        self.encoder = nn.Sequential(
            nn.Linear(2, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, channels),
        )
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        if residual:
            self.gamma = nn.Parameter(torch.full((1,), gamma_init))
        # ★ v2: 缓存已移除，每次 forward 在 x.device 上构造 pos

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def build_pos(h, w, device, dtype):
        y = torch.linspace(-1, 1, h, device=device, dtype=dtype)
        x = torch.linspace(-1, 1, w, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        pos = torch.stack([yy, xx], dim=-1).view(-1, 2)
        return pos

    def forward(self, x):
        identity = x
        _, c, h, w = x.shape

        # ★ v2: 每次在 x.device 上构造 pos，彻底消灭 save/load 设备不一致
        pos = self.build_pos(h, w, x.device, x.dtype)
        gate = self.encoder(pos).view(1, h, w, c).permute(0, 3, 1, 2)

        if self.gate_act == "sigmoid":
            gate = torch.sigmoid(gate)
        else:
            gate = F.relu(gate)

        out = self.proj(self.norm(x) * gate)
        if self.residual:
            # gamma-safe
            if hasattr(self, "gamma"):
                return identity + self.gamma * out
            else:
                return identity + out
        return out


# ═══════════════════════════════════════════════════════════════════════════
#  ★ R3 Rebuttal: 替代特征精炼策略（审稿人要求对比的 3 类方案）
# ═══════════════════════════════════════════════════════════════════════════

class ScaleAwareResidual(nn.Module):
    """
    尺度感知残差增强 (Scale-Aware Residual Enhancement)

    对应审稿人 R3-1 的 "scale-aware residual enhancement" 替代方案。
    每个尺度独立做 Conv-BN-ReLU-Conv-BN 残差块，无跨尺度交互。
    与 SCALE 放在完全相同的架构位置（encoder 输出后、decoder 输入前）。

    设计原则:
        - 每个 P_s 独立处理，证明 Cross 的跨尺度交互不是"免费午餐"
        - 参数量与 Cross + CF + ELA 大致可比，保证公平对比
    """
    def __init__(self, channels=(256, 256, 256)):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, c, 3, padding=1, bias=False),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=True),
                nn.Conv2d(c, c, 3, padding=1, bias=False),
                nn.BatchNorm2d(c),
            ) for c in channels
        ])
        # 可学习残差权重，初始=0 保证恒等起步
        self.gamma = nn.Parameter(torch.zeros(len(channels), 1, 1, 1))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, feats):
        return [p + self.gamma[i] * block(p) for i, (p, block) in enumerate(zip(feats, self.blocks))]


class DynamicScaleAggregation(nn.Module):
    """
    动态尺度聚合 (Dynamic Scale Aggregation)

    对应审稿人 R3-1 的 "dynamic scale aggregation" 替代方案。
    使用可学习权重对多尺度特征做加权融合（类似简化 BiFPN 的 fast normalized fusion）。

    设计原则:
        - 允许跨尺度信息流动，但方式与 Cross 的 self-attention 完全不同
        - 用 softmax 归一化权重，避免 scale 差异
    """
    def __init__(self, channels=256, num_levels=3):
        super().__init__()
        self.num_levels = num_levels
        # 每个输出 level 对所有输入 level 的权重
        self.weights = nn.Parameter(torch.ones(num_levels, num_levels))
        self.projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, 1, bias=False),
                nn.BatchNorm2d(channels),
            ) for _ in range(num_levels)
        ])
        self.gamma = nn.Parameter(torch.zeros(num_levels, 1, 1, 1))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, feats):
        w = F.softmax(self.weights, dim=1)  # [num_levels, num_levels]
        outs = []
        for i, p in enumerate(feats):
            h_i, w_i = p.shape[2:]
            fused = sum(
                w[i, j] * F.interpolate(
                    feats[j], size=(h_i, w_i), mode="bilinear", align_corners=False
                )
                for j in range(self.num_levels)
            )
            outs.append(p + self.gamma[i] * self.projs[i](fused))
        return outs


class FrequencyAwareReconstruction(nn.Module):
    """
    频率感知重构 (Frequency-Aware Reconstruction)

    对应审稿人 R3-1 的 "frequency-aware reconstruction" 替代方案。
    通过 FFT 分离高低频分量，分别处理后融合。

    设计原则:
        - 与 Cross 的空间/通道注意力完全不同的归纳偏置
        - 低频捕获全局结构，高频捕获边缘/纹理（对缺陷检测场景有意义）
    """
    def __init__(self, channels=256, low_ratio=0.25):
        super().__init__()
        self.low_ratio = low_ratio
        self.high_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.low_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        # 每层独立的 gamma
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def _fft_hilo(x, low_ratio=0.25):
        """FFT 分离高低频: 低频在频谱中心，高频在边缘"""
        freq = torch.fft.rfft2(x, norm="ortho")
        _, _, h, w = freq.shape
        # 低频 mask: 频谱中心的 low_ratio 区域
        ch, cw = max(1, int(h * low_ratio)), max(1, int(w * low_ratio))
        mask = torch.zeros_like(freq)
        mask[:, :, :ch, :cw] = 1.0
        low = torch.fft.irfft2(freq * mask, s=x.shape[2:], norm="ortho")
        high = x - low
        return low, high

    def forward(self, feats):
        outs = []
        for p in feats:
            low, high = self._fft_hilo(p, self.low_ratio)
            low_feat = self.low_conv(low)
            high_feat = self.high_conv(high)
            delta = self.fuse(torch.cat([low_feat, high_feat], dim=1))
            outs.append(p + self.gamma * delta)
        return outs


# ═══════════════════════════════════════════════════════════════════════════
#  ★ Path A: GatedCalibration — 并行分支门控校准器
# ═══════════════════════════════════════════════════════════════════════════

class GatedCalibration(nn.Module):
    """
    标量门控校准器 — 并行分支的自适应融合

    P̂_s = P_s + Σ_b  α_{s,b} · ΔP_{s,b}

    两种模式:
      gated=True:  α = σ(w)  可学标量, w_init=-2.0 → σ≈0.12 (接近恒等起步)
      gated=False: α = 1.0   纯并行等权求和 (parallel_nogate 对照)

    参数量: gated时 3 scale × N branch 个标量, 否则 0
    """
    def __init__(self, num_scales=3, branch_names=('cross', 'cf', 'ela'),
                 gated=True, bias_init=-2.0):
        super().__init__()
        self.num_scales = num_scales
        self.branch_names = tuple(branch_names)
        self.num_branches = len(branch_names)
        self.gated = gated
        if gated:
            self.weight = nn.Parameter(
                torch.full((num_scales, self.num_branches), bias_init)
            )
        else:
            self.weight = None

    def forward(self, identity, deltas):
        """
        identity: [P3, P4, P5]  原始特征
        deltas:   {'cross': [Δ3,Δ4,Δ5], 'cf': [...], 'ela': [...]}
        返回:     [P̂3, P̂4, P̂5]
        """
        alpha = torch.sigmoid(self.weight) if self.gated else None
        outs = []
        for s in range(self.num_scales):
            out_s = identity[s]
            for b, name in enumerate(self.branch_names):
                if name in deltas:
                    w = alpha[s, b] if self.gated else 1.0
                    out_s = out_s + w * deltas[name][s]
            outs.append(out_s)
        return outs

    def get_contributions(self):
        """返回可解释的分支/尺度贡献权重 (仅 gated 模式)"""
        if not self.gated:
            return None
        alpha = torch.sigmoid(self.weight)
        return {
            name: [round(alpha[s, b].item(), 4) for s in range(self.num_scales)]
            for b, name in enumerate(self.branch_names)
        }


# ═══════════════════════════════════════════════════════════════════════════
#  ★ Path A: CoordAttGated — CoordAtt + gamma 残差包装器 (延后使用)
# ═══════════════════════════════════════════════════════════════════════════

class CoordAttGated(nn.Module):
    """
    CoordAtt 包装器 — 添加 gamma 残差以匹配 ELA/CFBlock 接口

    CoordAtt 标准输出: x ⊙ a_h ⊙ a_w (乘性注意力, 无残差)
    本包装器: x + gamma * (CoordAtt(x) - x)

    接口兼容 ELA/CFBlock, 可在 feat_enhancer 中 1:1 替换
    """
    def __init__(self, channels, reduction=32, gamma_init=1.0):
        super().__init__()
        from ultralytics.nn.extra_modules.attention import CoordAtt
        self.attn = CoordAtt(channels, reduction)
        self.gamma = nn.Parameter(torch.full((1,), gamma_init))

    def forward(self, x):
        identity = x
        out = self.attn(x)          # x ⊙ a_h ⊙ a_w
        return identity + self.gamma * (out - identity)


# ═══════════════════════════════════════════════════════════════════════════
#  RTDETRFeatureEnhancer — 编排器（★ CHANGED: 新增 cross 阶段 + R3 替代模块）
# ═══════════════════════════════════════════════════════════════════════════

class RTDETRFeatureEnhancer(nn.Module):
    """
    Multi-Scale Feature Enhancement (MSFE) for RT-DETR

    ★ 与旧版的核心区别：新增 CrossScaleAttention 阶段

    处理流程:
        [P3, P4, P5]
            │
            ├─→ Stage "cross": CrossScaleAttention (跨尺度交互，★ 新增)
            │     ├─ Stream A: 全局上下文 (scale-level self-attention)
            │     └─ Stream B: 空间细节 (bidirectional top-down/bottom-up)
            │
            ├─→ Stage "cf": CFBlock (空间注意力)
            ├─→ Stage "coord": CoordGate (坐标门控)
            └─→ Stage "ela": ELA (通道-空间精炼)
            │
        [P3', P4', P5']

    所有阶段:
    - 可通过 stage_order 自由排列组合
    - 可通过 xxx_scales 控制在哪些 scale 上启用
    - 均有残差 + gamma 保护，初始 ≈ 恒等映射
    """

    def __init__(
        self,
        channels=(256, 256, 256),
        # ─── 模块开关 ───
        use_cross=True,             # ★ NEW: 跨尺度注意力
        use_cf=True,
        use_coord=False,
        use_ela=True,
        # ─── 各 scale 开关 ───
        cf_scales=(False, False, True),
        coord_scales=(False, False, False),
        ela_scales=(True, True, True),
        # ─── 执行顺序（★ 新增 "cross"） ───
        stage_order=("cross", "cf", "coord", "ela"),
        # ─── CFBlock 参数 ───
        num_heads=8,
        inter_channels=64,
        mlp_ratio=1.0,
        drop_rate=0.0,
        drop_path_rate=0.05,            # ★ v2: 0.1 → 0.05
        # ─── ELA 参数 ───
        ela_variant="B",
        ela_share_hw=True,
        # ─── CoordGate 参数 ───
        coord_hidden_channels=None,
        coord_gate_act="sigmoid",
        coord_residual=True,
        coord_use_norm=True,
        # ─── CrossScaleAttention 参数 ───
        cross_num_heads=4,
        cross_use_spatial=True,
        cross_bidirectional=True,
        # ─── ★ v2: 统一 gamma 初始值 ───
        gamma_init=1e-3,
        # ─── ★ R3 Rebuttal: 替代精炼模块 + 显式残差输出 ───
        alt_module=None,                # None | "scale_aware" | "dynamic_scale" | "freq_aware"
        residual_output=False,          # True → 显式 P̂ = P + ΔP 残差校准
        # ─── ★ Path A: 并行模式 + 门控 ───
        mode='sequential',              # 'sequential' | 'parallel'
        gated=False,                    # True → GatedCalibration, False → pure parallel sum
        gate_bias_init=-2.0,            # 门控偏置初始值 (only if gated=True)
    ):
        super().__init__()
        num_scales = len(channels)
        assert num_scales == len(cf_scales) == len(coord_scales) == len(ela_scales), \
            "channels / cf_scales / coord_scales / ela_scales length mismatch"

        # ─── ★ Path A: 模式 & 门控存储 ───
        assert mode in ('sequential', 'parallel'), f"Unknown mode: {mode}"
        self.mode = mode
        self.gated = gated

        # ★ CHANGED: 新增 "cross" 到合法 stage 列表
        valid_stages = {"cross", "cf", "coord", "ela"}
        self.stage_order = tuple(s.lower() for s in stage_order if s)
        if not self.stage_order:
            self.stage_order = ("cross", "cf", "coord", "ela")
        unknown = [s for s in self.stage_order if s not in valid_stages]
        if unknown:
            raise ValueError(f"Unknown stage_order entries: {unknown}")

        # ─── ★ NEW: Cross-Scale Attention ───
        if use_cross:
            self.cross_scale = CrossScaleAttention(
                channels=channels[0],
                num_scales=num_scales,
                num_heads=cross_num_heads,
                use_spatial=cross_use_spatial,
                bidirectional=cross_bidirectional,
                gamma_init=gamma_init,              # ★ v2
            )
        else:
            self.cross_scale = None

        # ─── CF Blocks ───
        self.cf_blocks = nn.ModuleList()
        for c, enable in zip(channels, cf_scales):
            if use_cf and enable:
                self.cf_blocks.append(
                    CFBlock(
                        channels=c,
                        num_heads=num_heads,
                        inter_channels=inter_channels,
                        mlp_ratio=mlp_ratio,
                        drop_rate=drop_rate,
                        drop_path_rate=drop_path_rate,
                        gamma_init=gamma_init,          # ★ v2
                    )
                )
            else:
                self.cf_blocks.append(nn.Identity())

        # ─── Coord Blocks ───
        self.coord_blocks = nn.ModuleList()
        for c, enable in zip(channels, coord_scales):
            if use_coord and enable:
                self.coord_blocks.append(
                    CoordGate(
                        channels=c,
                        hidden_channels=coord_hidden_channels,
                        gate_act=coord_gate_act,
                        residual=coord_residual,
                        use_norm=coord_use_norm,
                        gamma_init=gamma_init,          # ★ v2
                    )
                )
            else:
                self.coord_blocks.append(nn.Identity())

        # ─── ELA Blocks ───
        self.ela_blocks = nn.ModuleList()
        for c, enable in zip(channels, ela_scales):
            if use_ela and enable:
                self.ela_blocks.append(
                    ELA(
                        channels=c,
                        variant=ela_variant,
                        share_hw=ela_share_hw,
                        gamma_init=gamma_init,          # ★ v2
                    )
                )
            else:
                self.ela_blocks.append(nn.Identity())

        # ─── ★ R3 Rebuttal: 替代精炼模块 ───
        self.alt_module = None
        self.residual_output = residual_output
        if alt_module is not None:
            alt = alt_module.strip().lower()
            if alt == "scale_aware":
                self.alt_module = ScaleAwareResidual(channels=channels)
            elif alt == "dynamic_scale":
                self.alt_module = DynamicScaleAggregation(
                    channels=channels[0], num_levels=num_scales
                )
            elif alt == "freq_aware":
                self.alt_module = FrequencyAwareReconstruction(
                    channels=channels[0], low_ratio=0.25
                )
            else:
                raise ValueError(
                    f"Unknown alt_module='{alt_module}'. "
                    f"Valid: scale_aware, dynamic_scale, freq_aware"
                )
            if alt_module is not None:
                n_params = sum(p.numel() for p in self.alt_module.parameters())
                print(f"[RTDETRFeatureEnhancer] alt_module={alt} params={n_params:,}")

        # ─── ★ Path A: 并行模式门控校准器 ───
        self.gate = None
        if self.mode == 'parallel':
            active_branches = []
            if use_cross:
                active_branches.append('cross')
            if use_cf and any(not isinstance(b, nn.Identity) for b in self.cf_blocks):
                active_branches.append('cf')
            if use_ela and any(not isinstance(b, nn.Identity) for b in self.ela_blocks):
                active_branches.append('ela')

            self.gate = GatedCalibration(
                num_scales=num_scales,
                branch_names=active_branches,
                gated=self.gated,
                bias_init=gate_bias_init,
            )

            # 门控模式下冻结内部 gamma，门控权成为唯一缩放因子
            if self.gated:
                self._freeze_gammas()

            print(
                f"[RTDETRFeatureEnhancer] mode=parallel gated={self.gated} "
                f"branches={active_branches} "
                + (f"gate_params={sum(p.numel() for p in self.gate.parameters())}" if self.gated else "")
            )

        # ─── 便捷属性 ───
        self.has_cf = use_cf and any(not isinstance(b, nn.Identity) for b in self.cf_blocks)
        self.has_ela = use_ela and any(not isinstance(b, nn.Identity) for b in self.ela_blocks)

    # ═════════════════════════════════════════════════════════════════════
    #  辅助方法
    # ═════════════════════════════════════════════════════════════════════

    def _freeze_gammas(self):
        """门控模式下冻结所有内部 gamma 参数 (gate 成为唯一缩放因子)"""
        frozen = 0
        for module in self._collect_active_modules():
            for name, param in module.named_parameters():
                if 'gamma' in name:
                    param.requires_grad = False
                    frozen += 1
        if frozen > 0:
            print(f"[RTDETRFeatureEnhancer] frozen {frozen} internal gamma params for gated mode")

    def _collect_active_modules(self):
        """收集所有活跃子模块 (用于 gamma 冻结)"""
        modules = []
        if self.cross_scale is not None:
            modules.append(self.cross_scale)
        for b in self.cf_blocks:
            if not isinstance(b, nn.Identity):
                modules.append(b)
        for b in self.ela_blocks:
            if not isinstance(b, nn.Identity):
                modules.append(b)
        for b in self.coord_blocks:
            if not isinstance(b, nn.Identity):
                modules.append(b)
        return modules

    @staticmethod
    def _apply_stage(blocks, feats):
        return [block(x) for block, x in zip(blocks, feats)]

    def forward(self, feats):
        assert isinstance(feats, (list, tuple)), \
            "RTDETRFeatureEnhancer expects list/tuple of feature maps"
        assert len(feats) == len(self.cf_blocks), \
            f"expected {len(self.cf_blocks)} features, got {len(feats)}"

        # ★ R3 Rebuttal: 替代模块优先
        if self.alt_module is not None:
            outs = self.alt_module(feats)
            if self.residual_output:
                return [p + (o - p) for p, o in zip(feats, outs)]
            return outs

        # ─── ★ Path A: 并行模式（各分支独立从 identity 出发） ───
        if self.mode == 'parallel':
            identity = [f.clone() for f in feats]
            deltas = {}

            # Cross 分支（跨尺度，需整体输入）
            if self.cross_scale is not None:
                cross_out = self.cross_scale(list(identity))
                deltas['cross'] = [c - i for c, i in zip(cross_out, identity)]

            # CF 分支（每尺度独立，从 identity 出发）
            if self.has_cf:
                cf_out = self._apply_stage(self.cf_blocks, list(identity))
                deltas['cf'] = [c - i for c, i in zip(cf_out, identity)]

            # ELA 分支（每尺度独立，从 identity 出发）
            if self.has_ela:
                ela_out = self._apply_stage(self.ela_blocks, list(identity))
                deltas['ela'] = [e - i for e, i in zip(ela_out, identity)]

            # 门控融合 (gated=False 时 α 恒为 1.0)
            return self.gate(identity, deltas)

        # ─── 原有 sequential 模式（默认，向后兼容） ───
        outs = list(feats)
        for stage in self.stage_order:
            if stage == "cross":
                # ★ NEW: 跨尺度注意力
                if self.cross_scale is not None:
                    outs = self.cross_scale(outs)
            elif stage == "cf":
                outs = self._apply_stage(self.cf_blocks, outs)
            elif stage == "coord":
                outs = self._apply_stage(self.coord_blocks, outs)
            elif stage == "ela":
                outs = self._apply_stage(self.ela_blocks, outs)

        # ★ P0 Rebuttal: 显式残差校准 P̂ = P + ΔP
        if self.residual_output:
            return [p + (o - p) for p, o in zip(feats, outs)]
        return outs
