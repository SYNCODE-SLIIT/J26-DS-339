"""Parameter-matched neural models and musical losses for BPDR-STS v2/v2.1: Entangled, BPDR-BiGRU, BPDR-CNN-BiGRU."""

from typing import List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .contracts import MusicalTargetSpan, SyllableSpan
from .decomposition import SCALES, analyze_phrase_structure

BOUNDARY_FEATURE_DIM = 8
PITCH_FEATURE_DIM = 6
DIATONIC_DEGREE_OFFSETS: Tuple[float, ...] = (
    -12.0,
    -10.0,
    -8.0,
    -7.0,
    -5.0,
    -3.0,
    -1.0,
    0.0,
    2.0,
    4.0,
    5.0,
    7.0,
    9.0,
    11.0,
    12.0,
)
NUM_DIATONIC_DEGREES = len(DIATONIC_DEGREE_OFFSETS)


def spans_to_feature_tensors(
    spans: Sequence[SyllableSpan],
    total_duration_s: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract speech-only boundary (X_B: [T, 8]) and prosodic pitch (X_P: [T, 6]) features.

    Zero target leakage: uses only spoken syllable boundaries, pauses, prominence, energy, and relative F0 contour.
    """
    n = len(spans)
    if n == 0:
        return (
            np.zeros((0, BOUNDARY_FEATURE_DIM), dtype=np.float32),
            np.zeros((0, PITCH_FEATURE_DIM), dtype=np.float32),
        )

    dur_total = max(float(total_duration_s), 0.1)
    energies = np.array([s.mean_energy_db for s in spans], dtype=np.float32)
    e_med = float(np.median(energies))
    phrase_info = analyze_phrase_structure(spans)
    prec_pause = phrase_info["preceding_pause_s"]
    foll_pause = phrase_info["following_pause_s"]
    is_end = phrase_info["is_phrase_end"]
    phrase_pos = phrase_info["phrase_pos"]
    prominence = phrase_info["prominence"]

    x_b = np.zeros((n, BOUNDARY_FEATURE_DIM), dtype=np.float32)
    x_p = np.zeros((n, PITCH_FEATURE_DIM), dtype=np.float32)

    for i, sp in enumerate(spans):
        dur = max(0.03, float(sp.duration_s))
        v_dur = max(0.01, float(sp.vowel_core_end_s - sp.vowel_core_start_s))
        prev_gap = float(prec_pause[i]) if i > 0 else 0.0
        next_gap = float(foll_pause[i])
        norm_pos = float(np.clip(sp.peak_s / dur_total, 0.0, 1.0))

        x_b[i, 0] = float(np.log(dur))
        x_b[i, 1] = float(np.clip(v_dur / dur, 0.0, 1.0))
        x_b[i, 2] = float(np.clip(prev_gap, 0.0, 2.0))
        x_b[i, 3] = norm_pos
        x_b[i, 4] = float(np.clip((sp.mean_energy_db - e_med) / 20.0, -2.0, 2.0))
        x_b[i, 5] = float(np.clip(next_gap, 0.0, 2.0))
        x_b[i, 6] = 1.0 if is_end[i] else 0.0
        x_b[i, 7] = float(prominence[i])

        prev_delta = float(sp.rel_semitones - spans[i - 1].rel_semitones) if i > 0 else 0.0
        next_delta = float(spans[i + 1].rel_semitones - sp.rel_semitones) if i + 1 < n else 0.0
        x_p[i, 0] = float(np.clip(sp.rel_semitones / 12.0, -2.0, 2.0))
        x_p[i, 1] = float(np.clip(sp.f0_slope_semi_per_s / 24.0, -2.0, 2.0))
        x_p[i, 2] = float(np.clip(prev_delta / 12.0, -2.0, 2.0))
        x_p[i, 3] = float(np.clip(next_delta / 12.0, -2.0, 2.0))
        x_p[i, 4] = float(phrase_pos[i])
        x_p[i, 5] = 1.0 if is_end[i] else 0.0

    return x_b, x_p


def contour_consistency_loss(
    pred_rel_semi: torch.Tensor,
    speech_rel_semi: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Penalize reversals of syllable-to-syllable prosodic rise/fall direction (1 - cosine similarity)."""
    if pred_rel_semi.shape[1] < 2:
        return torch.zeros((), device=pred_rel_semi.device, dtype=pred_rel_semi.dtype)
    d_pred = (pred_rel_semi[:, 1:] - pred_rel_semi[:, :-1]) * (mask[:, 1:] * mask[:, :-1])
    d_sp = (speech_rel_semi[:, 1:] - speech_rel_semi[:, :-1]) * (mask[:, 1:] * mask[:, :-1])
    if float(d_sp.detach().abs().sum()) < 1e-6 or float(d_pred.detach().abs().sum()) < 1e-6:
        return torch.zeros((), device=pred_rel_semi.device, dtype=pred_rel_semi.dtype)
    cos = F.cosine_similarity(d_pred, d_sp, dim=-1, eps=1e-6)
    return torch.mean(1.0 - cos)


def diatonic_scale_loss(pred_rel_semi: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean circular semitone distance to the nearest major diatonic degree {0,2,4,5,7,9,11}."""
    degrees = torch.tensor([0.0, 2.0, 4.0, 5.0, 7.0, 9.0, 11.0], device=pred_rel_semi.device, dtype=pred_rel_semi.dtype)
    pc = torch.remainder(pred_rel_semi, 12.0).unsqueeze(-1)
    diff = torch.abs(pc - degrees)
    circ = torch.minimum(diff, 12.0 - diff)
    min_dist = torch.min(circ, dim=-1).values
    denom = torch.clamp(mask.sum(), min=1.0)
    return (min_dist * mask).sum() / denom


def diatonic_degree_ce_loss(
    degree_logits: torch.Tensor,
    target_rel_semi: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Masked cross-entropy loss against nearest discrete diatonic scale degree."""
    grid = torch.tensor(DIATONIC_DEGREE_OFFSETS, device=degree_logits.device, dtype=degree_logits.dtype)
    target_idx = torch.argmin(torch.abs(target_rel_semi.unsqueeze(-1) - grid), dim=-1)
    ce = F.cross_entropy(
        degree_logits.reshape(-1, degree_logits.shape[-1]),
        target_idx.reshape(-1),
        reduction="none",
        label_smoothing=0.05,
    ).reshape_as(mask)
    denom = torch.clamp(mask.sum(), min=1.0)
    return (ce * mask).sum() / denom


def interval_variance_loss(
    pred_rel_semi: torch.Tensor,
    target_rel_semi: torch.Tensor,
    mask: torch.Tensor,
    min_pitch_std: float = 2.8,
    min_interval_std: float = 2.2,
) -> torch.Tensor:
    """Prevent monotone L1 collapse by matching melodic pitch spread and note-to-note interval spread."""
    if pred_rel_semi.shape[1] < 3 or float(mask.sum()) < 3.0:
        return torch.zeros((), device=pred_rel_semi.device, dtype=pred_rel_semi.dtype)

    valid = mask > 0.5
    p_vals = pred_rel_semi[valid]
    t_vals = target_rel_semi[valid]
    if p_vals.numel() < 3:
        return torch.zeros((), device=pred_rel_semi.device, dtype=pred_rel_semi.dtype)

    p_std = torch.sqrt(torch.var(p_vals, unbiased=False) + 1e-6)
    t_std = torch.sqrt(torch.var(t_vals, unbiased=False) + 1e-6)
    ref_p_std = torch.clamp(t_std, min=min_pitch_std)
    loss_p_std = F.relu(ref_p_std - p_std) + 0.25 * torch.abs(p_std - ref_p_std)

    pair_mask = (mask[:, 1:] * mask[:, :-1]) > 0.5
    dp = (pred_rel_semi[:, 1:] - pred_rel_semi[:, :-1])[pair_mask]
    dt = (target_rel_semi[:, 1:] - target_rel_semi[:, :-1])[pair_mask]
    if dp.numel() < 2:
        return loss_p_std

    dp_std = torch.sqrt(torch.var(dp, unbiased=False) + 1e-6)
    dt_std = torch.sqrt(torch.var(dt, unbiased=False) + 1e-6)
    ref_int_std = torch.clamp(dt_std, min=min_interval_std)
    loss_int_std = F.relu(ref_int_std - dp_std) + 0.25 * torch.abs(dp_std - ref_int_std)
    return loss_p_std + loss_int_std


def cadential_resolution_loss(
    pred_rel_semi: torch.Tensor,
    is_phrase_end: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Encourage phrase-final syllables to resolve onto tonic (0) or dominant (7) scale degrees."""
    cad_mask = (is_phrase_end > 0.5).to(pred_rel_semi.dtype) * mask
    if float(cad_mask.sum()) < 0.5:
        return torch.zeros((), device=pred_rel_semi.device, dtype=pred_rel_semi.dtype)
    cad_degrees = torch.tensor([0.0, 7.0], device=pred_rel_semi.device, dtype=pred_rel_semi.dtype)
    pc = torch.remainder(pred_rel_semi, 12.0).unsqueeze(-1)
    diff = torch.abs(pc - cad_degrees)
    circ = torch.minimum(diff, 12.0 - diff)
    min_dist = torch.min(circ, dim=-1).values
    return (min_dist * cad_mask).sum() / torch.clamp(cad_mask.sum(), min=1.0)


class EntangledSTSModel(nn.Module):
    """Parameter-matched entangled BiGRU baseline over concatenated [X_B, X_P] with diatonic degree head."""

    def __init__(self, hidden_size: int = 46, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=BOUNDARY_FEATURE_DIM + PITCH_FEATURE_DIM,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        d_out = hidden_size * 2
        self.dur_head = nn.Sequential(nn.Linear(d_out, 32), nn.ReLU(), nn.Linear(32, 1))
        self.pitch_degree_head = nn.Sequential(nn.Linear(d_out, 48), nn.ReLU(), nn.Linear(48, NUM_DIATONIC_DEGREES))
        self.pitch_alpha = nn.Parameter(torch.tensor(0.85))
        self.register_buffer("diatonic_grid", torch.tensor(DIATONIC_DEGREE_OFFSETS, dtype=torch.float32))

    def forward_with_logits(
        self, x_b: torch.Tensor, x_p: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.cat([x_b, x_p], dim=-1)
        h, _ = self.gru(x)
        pred_log_dur = self.dur_head(h).squeeze(-1)
        degree_logits = self.pitch_degree_head(h)
        probs = F.softmax(degree_logits / 0.65, dim=-1)
        degree_pitch = torch.sum(probs * self.diatonic_grid, dim=-1)
        speech_rel = x_p[..., 0] * 12.0
        alpha = torch.clamp(self.pitch_alpha, 0.35, 1.5)
        pred_rel_semi = degree_pitch + alpha * 0.35 * speech_rel
        zero_ortho = torch.zeros((), device=x.device, dtype=x.dtype)
        return pred_log_dur, pred_rel_semi, degree_logits, zero_ortho

    def forward(
        self, x_b: torch.Tensor, x_p: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pred_log_dur, pred_rel_semi, _, zero_ortho = self.forward_with_logits(x_b, x_p)
        return pred_log_dur, pred_rel_semi, zero_ortho


class BPDRSTSModel(nn.Module):
    """Boundary-Pitch Disentangled Speech-to-Singing v2 model.

    1. BoundaryEncoder(X_B) -> h_B -> BoundaryDurationHead -> pred_log_dur_ratio
    2. PitchEncoder(X_P) -> h_P -> conditioned on projected h_B + pred_log_dur_ratio -> diatonic scale-degree logits + pitch
    3. Orthogonality penalty between h_B and h_P encourages factor disentanglement.
    """

    def __init__(self, hidden_size: int = 32, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.boundary_encoder = nn.GRU(
            input_size=BOUNDARY_FEATURE_DIM,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.pitch_encoder = nn.GRU(
            input_size=PITCH_FEATURE_DIM,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        d_stream = hidden_size * 2
        self.dur_head = nn.Sequential(nn.Linear(d_stream, 32), nn.ReLU(), nn.Linear(32, 1))
        self.boundary_proj = nn.Linear(d_stream + 1, 24)
        self.pitch_degree_head = nn.Sequential(
            nn.Linear(d_stream + 24, 48), nn.ReLU(), nn.Linear(48, NUM_DIATONIC_DEGREES)
        )
        self.pitch_alpha = nn.Parameter(torch.tensor(0.85))
        self.register_buffer("diatonic_grid", torch.tensor(DIATONIC_DEGREE_OFFSETS, dtype=torch.float32))

    def forward_with_logits(
        self, x_b: torch.Tensor, x_p: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_b, _ = self.boundary_encoder(x_b)
        h_p, _ = self.pitch_encoder(x_p)

        pred_log_dur = self.dur_head(h_b).squeeze(-1)
        b_cond = torch.relu(self.boundary_proj(torch.cat([h_b, pred_log_dur.unsqueeze(-1)], dim=-1)))
        degree_logits = self.pitch_degree_head(torch.cat([h_p, b_cond], dim=-1))
        probs = F.softmax(degree_logits / 0.65, dim=-1)
        degree_pitch = torch.sum(probs * self.diatonic_grid, dim=-1)
        speech_rel = x_p[..., 0] * 12.0
        alpha = torch.clamp(self.pitch_alpha, 0.35, 1.5)
        pred_rel_semi = degree_pitch + alpha * 0.35 * speech_rel

        cos_sim = F.cosine_similarity(h_b, h_p, dim=-1)
        ortho_loss = torch.mean(cos_sim * cos_sim)
        return pred_log_dur, pred_rel_semi, degree_logits, ortho_loss

    def forward(
        self, x_b: torch.Tensor, x_p: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pred_log_dur, pred_rel_semi, _, ortho_loss = self.forward_with_logits(x_b, x_p)
        return pred_log_dur, pred_rel_semi, ortho_loss


class _ResidualConvBiGRUEncoder(nn.Module):
    """Residual 2-layer Conv1d(k=3, p=1) + LayerNorm + GELU front-end followed by a 1-layer BiGRU."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 38,
        conv_channels: int = 38,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_proj = nn.Linear(input_size, conv_channels)
        self.conv1 = nn.Conv1d(conv_channels, conv_channels, kernel_size=3, padding=1)
        self.norm1 = nn.LayerNorm(conv_channels)
        self.conv2 = nn.Conv1d(conv_channels, conv_channels, kernel_size=3, padding=1)
        self.norm2 = nn.LayerNorm(conv_channels)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(
            input_size=conv_channels,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.in_proj(x)
        h = self.conv1(h0.transpose(1, 2)).transpose(1, 2)
        h = F.gelu(self.norm1(h))
        h = self.dropout(h)
        h = self.conv2(h.transpose(1, 2)).transpose(1, 2)
        h = F.gelu(self.norm2(h))
        h = h + h0
        out, _ = self.gru(h)
        return out


class BPDRCNNBiGRUModel(nn.Module):
    """Hybrid CNN + BiGRU Boundary-Pitch Disentangled Speech-to-Singing v2.1 model.

    Each disentangled stream (BoundaryEncoder on X_B dim=8, PitchEncoder on X_P dim=6)
    uses a residual 2-layer Conv1d(kernel_size=3, padding=1) + LayerNorm + GELU front-end
    followed by a 1-layer BiGRU, feeding the same duration, boundary-conditioned 15-degree
    diatonic pitch head, and orthogonality penalty as BPDRSTSModel.
    """

    def __init__(self, hidden_size: int = 38, conv_channels: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        c_dim = hidden_size if conv_channels is None else conv_channels
        self.boundary_encoder = _ResidualConvBiGRUEncoder(
            input_size=BOUNDARY_FEATURE_DIM,
            hidden_size=hidden_size,
            conv_channels=c_dim,
            dropout=dropout,
        )
        self.pitch_encoder = _ResidualConvBiGRUEncoder(
            input_size=PITCH_FEATURE_DIM,
            hidden_size=hidden_size,
            conv_channels=c_dim,
            dropout=dropout,
        )
        d_stream = hidden_size * 2
        self.dur_head = nn.Sequential(nn.Linear(d_stream, 32), nn.ReLU(), nn.Linear(32, 1))
        self.boundary_proj = nn.Linear(d_stream + 1, 24)
        self.pitch_degree_head = nn.Sequential(
            nn.Linear(d_stream + 24, 48), nn.ReLU(), nn.Linear(48, NUM_DIATONIC_DEGREES)
        )
        self.pitch_alpha = nn.Parameter(torch.tensor(0.85))
        self.register_buffer("diatonic_grid", torch.tensor(DIATONIC_DEGREE_OFFSETS, dtype=torch.float32))

    def forward_with_logits(
        self, x_b: torch.Tensor, x_p: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_b = self.boundary_encoder(x_b)
        h_p = self.pitch_encoder(x_p)

        pred_log_dur = self.dur_head(h_b).squeeze(-1)
        b_cond = torch.relu(self.boundary_proj(torch.cat([h_b, pred_log_dur.unsqueeze(-1)], dim=-1)))
        degree_logits = self.pitch_degree_head(torch.cat([h_p, b_cond], dim=-1))
        probs = F.softmax(degree_logits / 0.65, dim=-1)
        degree_pitch = torch.sum(probs * self.diatonic_grid, dim=-1)
        speech_rel = x_p[..., 0] * 12.0
        alpha = torch.clamp(self.pitch_alpha, 0.35, 1.5)
        pred_rel_semi = degree_pitch + alpha * 0.35 * speech_rel

        cos_sim = F.cosine_similarity(h_b, h_p, dim=-1)
        ortho_loss = torch.mean(cos_sim * cos_sim)
        return pred_log_dur, pred_rel_semi, degree_logits, ortho_loss

    def forward(
        self, x_b: torch.Tensor, x_p: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pred_log_dur, pred_rel_semi, _, ortho_loss = self.forward_with_logits(x_b, x_p)
        return pred_log_dur, pred_rel_semi, ortho_loss


def build_model(arch: str, **kwargs) -> nn.Module:
    """Instantiate a parameter-matched BPDR-STS model by architecture name."""
    key = arch.strip().lower()
    if key == "entangled":
        return EntangledSTSModel(**kwargs)
    if key == "bpdr_bigru":
        return BPDRSTSModel(**kwargs)
    if key == "bpdr_cnn_bigru":
        return BPDRCNNBiGRUModel(**kwargs)
    raise ValueError(
        f"Unknown architecture '{arch}'. Expected one of: 'entangled', 'bpdr_bigru', 'bpdr_cnn_bigru'."
    )


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a PyTorch module."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def predictions_to_target_spans(
    spans: Sequence[SyllableSpan],
    speaker_median_hz: float,
    pred_log_dur_ratio: np.ndarray,
    pred_rel_semitones: np.ndarray,
    scale: str = "major",
    snap_to_scale: bool = True,
    ablation_mode: str = "full",
    min_dur_scale: float = 0.85,
    max_dur_scale: float = 2.8,
    register_lift_semitones: float = 4.5,
    register_lift_st: Optional[float] = None,
    preserve_decoded_degrees: bool = False,
) -> List[MusicalTargetSpan]:
    """Convert predicted log-duration ratios and relative pitches into expressive MusicalTargetSpan list."""
    if not spans or speaker_median_hz <= 0:
        return []

    allowed = SCALES.get(scale, SCALES["major"])
    spoken_midi = 69.0 + 12.0 * np.log2(speaker_median_hz / 440.0)
    effective_lift = float(register_lift_st) if register_lift_st is not None else float(register_lift_semitones)
    lift = 0.0 if ablation_mode == "duration_only" else effective_lift
    center_midi = int(round(spoken_midi + lift))
    tonic_pc = center_midi % 12
    dom_pc = (tonic_pc + 7) % 12
    pool = sorted([o * 12 + tonic_pc + d for o in range(2, 8) for d in allowed])
    tonic_pool = [m for m in pool if m % 12 == tonic_pc]
    cadence_pool = [m for m in pool if m % 12 in (tonic_pc, dom_pc)]

    phrase_info = analyze_phrase_structure(spans)
    is_end = phrase_info["is_phrase_end"]
    phrase_ids = phrase_info["phrase_id"]
    last_phrase_id = phrase_ids[-1]

    targets: List[MusicalTargetSpan] = []
    prev_midi: Optional[int] = None

    for i, sp in enumerate(spans):
        if ablation_mode == "pitch_only":
            dur_scale = 1.0
        else:
            dur_scale = float(np.clip(np.exp(float(pred_log_dur_ratio[i])), min_dur_scale, max_dur_scale))
            if is_end[i]:
                # Sustain phrase-final syllables so phrases end musically instead of cutting off short
                dur_scale = float(np.clip(max(dur_scale, 1.85), min_dur_scale, max_dur_scale))

        if ablation_mode == "duration_only":
            desired_midi = float(center_midi) + float(sp.rel_semitones)
            target_midi = int(round(desired_midi))
            target_hz = float(440.0 * (2.0 ** ((desired_midi - 69.0) / 12.0)))
        else:
            desired_midi = float(center_midi) + float(pred_rel_semitones[i])
            if snap_to_scale:
                if is_end[i]:
                    use_pool = tonic_pool if (phrase_ids[i] == last_phrase_id or phrase_ids[i] % 2 == 1) else cadence_pool
                    target_midi = int(min(use_pool, key=lambda m: abs(m - desired_midi)))
                else:
                    target_midi = int(min(pool, key=lambda m: abs(m - desired_midi)))
                    if (not preserve_decoded_degrees) and prev_midi is not None and target_midi == prev_midi and i > 0:
                        sp_delta = float(sp.rel_semitones - spans[i - 1].rel_semitones)
                        if abs(sp_delta) >= 0.8:
                            idx = pool.index(target_midi)
                            step = 1 if sp_delta > 0 else -1
                            target_midi = pool[int(np.clip(idx + step, 0, len(pool) - 1))]
                target_hz = float(440.0 * (2.0 ** ((target_midi - 69) / 12.0)))
            else:
                target_midi = int(round(desired_midi))
                target_hz = float(440.0 * (2.0 ** ((desired_midi - 69.0) / 12.0)))

        prev_midi = target_midi
        targets.append(
            MusicalTargetSpan(
                span_id=sp.span_id,
                onset_s=sp.onset_s,
                offset_s=sp.offset_s,
                vowel_core_start_s=sp.vowel_core_start_s,
                vowel_core_end_s=sp.vowel_core_end_s,
                source_f0_hz=sp.median_f0_hz,
                target_f0_hz=round(target_hz, 3),
                target_midi=target_midi,
                target_duration_s=round(sp.duration_s * dur_scale, 4),
                duration_scale=round(dur_scale, 4),
            )
        )
    return targets
