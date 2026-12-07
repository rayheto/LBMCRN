"""Tier 3A frozen self-supervised feature distillation for speech enhancement.

Implements the frozen-feature-extractor objective of arXiv:2311.11599v1 (Eq. 4):
only the enhancement network updates, while a frozen SSL teacher supplies layer-wise
targets. The loss is transcript-free and therefore works directly on online-mix rows.

Backends
--------
``mock``
    Deterministic pure-PyTorch multi-layer Conv1d extractor. Strictly frozen and
    ``eval()``-only so CPU/CI tests need no model download.
``wavlm_base_plus``
    ``torchaudio.pipelines.WAVLM_BASE_PLUS`` when available; falls back to Hugging Face
    ``microsoft/wavlm-base-plus`` (or ``model_name_or_path``/``source`` handling).
``hf_ssl``
    Any ``transformers.AutoModel`` checkpoint (e.g. ``microsoft/wavlm-base-plus``,
    ``utter-project/mHuBERT-147``) loaded with ``output_hidden_states=True``.
``multi``
    Weighted ensemble of teachers, for bilingual EN+ZH dual-teacher experiments.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from training.losses import (
    MIN_VALID_SAMPLES,
    TRAIN_BURN_IN_SAMPLES,
    TRAIN_TAIL_EXCLUDE,
)

SUPPORTED_SSL_BACKENDS = ("mock", "wavlm_base_plus", "hf_ssl", "multi")
SSL_ACTIVE_SCENARIOS = ("noisy", "pause_onset", "reverb", "clean")


class _MockFeatureExtractor(torch.nn.Module):
    """A tiny deterministic Conv1d stack used by zero-download unit tests."""

    def __init__(self, channels: tuple[int, ...] = (8, 12, 16, 20), seed: int = 2024):
        super().__init__()
        self.channels = tuple(int(c) for c in channels)
        generator = torch.Generator().manual_seed(int(seed))
        convs = []
        in_channels = 1
        for out_channels in self.channels:
            conv = torch.nn.Conv1d(
                in_channels, out_channels, kernel_size=5, padding=2, bias=True
            )
            torch.nn.init.normal_(conv.weight, mean=0.0, std=0.15, generator=generator)
            torch.nn.init.zeros_(conv.bias)
            convs.append(conv)
            in_channels = out_channels
        self.convs = torch.nn.ModuleList(convs)
        self.acts = torch.nn.ModuleList([torch.nn.GELU() for _ in self.channels])

    @property
    def num_layers(self) -> int:
        return len(self.channels)

    def forward(self, waveform: torch.Tensor) -> list[torch.Tensor]:
        hidden = waveform.unsqueeze(1)
        features: list[torch.Tensor] = []
        for conv, act in zip(self.convs, self.acts):
            hidden = act(conv(hidden))
            features.append(hidden)
        return features


class FrozenSSLFeatureLoss(torch.nn.Module):
    """Frozen SSL feature distillation (L1 + cosine) on the valid supervision region."""

    def __init__(
        self,
        backend: str = "mock",
        *,
        model_name_or_path: str | None = None,
        source: str | None = None,
        layers: list[int] | tuple[int, ...] | None = None,
        cosine_weight: float = 0.1,
        weight: float = 1.0,
        use_amp_bf16: bool = False,
        use_grad_checkpoint: bool = False,
        local_files_only: bool | None = None,
        teachers: list[dict[str, Any]] | None = None,
        sample_rate: int = 16000,
        burn_in_samples: int = TRAIN_BURN_IN_SAMPLES,
        tail_exclude_samples: int = TRAIN_TAIL_EXCLUDE,
        mock_channels: tuple[int, ...] = (8, 12, 16, 20),
        mock_seed: int = 2024,
        **_: Any,
    ) -> None:
        super().__init__()
        backend = str(backend)
        if backend not in SUPPORTED_SSL_BACKENDS:
            raise ValueError(
                f"Unsupported SSL backend {backend!r}; expected one of {SUPPORTED_SSL_BACKENDS}"
            )
        if float(cosine_weight) < 0.0:
            raise ValueError(f"cosine_weight must be non-negative, got {cosine_weight}")
        if float(weight) < 0.0:
            raise ValueError(f"weight must be non-negative, got {weight}")

        self.backend = backend
        self.model_name_or_path = model_name_or_path
        self.source = source
        self.layers = list(layers) if layers is not None else None
        self.cosine_weight = float(cosine_weight)
        self.weight = float(weight)
        self.use_amp_bf16 = bool(use_amp_bf16)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)
        self.local_files_only = local_files_only
        self.sample_rate = int(sample_rate)
        self.burn_in_samples = int(burn_in_samples)
        self.tail_exclude_samples = int(tail_exclude_samples)
        self.mock_channels = tuple(int(c) for c in mock_channels)
        self.mock_seed = int(mock_seed)

        if backend == "multi":
            if not teachers:
                raise ValueError("backend='multi' requires a non-empty 'teachers' list")
            self.teachers = torch.nn.ModuleList(
                [
                    FrozenSSLFeatureLoss(**dict(teacher_cfg))
                    for teacher_cfg in teachers
                ]
            )
            self.teacher = None
        else:
            self.teachers = None
            if backend == "mock":
                self.teacher = _MockFeatureExtractor(
                    channels=self.mock_channels, seed=self.mock_seed
                )
            elif backend == "hf_ssl":
                self.teacher = self._load_hf_teacher()
            else:  # wavlm_base_plus
                self.teacher = self._load_wavlm_teacher()
            self._freeze_module(self.teacher)
        # Multi teachers freeze themselves in their own constructors.
        self.train(False)

    # ------------------------------------------------------------------ loading
    @staticmethod
    def _freeze_module(module: torch.nn.Module) -> None:
        for param in module.parameters():
            param.requires_grad_(False)
        module.eval()

    def _want_hf(self) -> bool:
        if self.source is not None and str(self.source).lower() in (
            "hf",
            "huggingface",
            "transformers",
        ):
            return True
        if self.model_name_or_path:
            candidate = Path(str(self.model_name_or_path)).expanduser()
            return not candidate.exists()
        return False

    def _load_hf_teacher(self) -> torch.nn.Module:
        try:
            from transformers import AutoModel  # lazy: optional dependency
        except Exception as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "backend='hf_ssl' requires the optional 'transformers' package"
            ) from exc
        name = self.model_name_or_path or "microsoft/wavlm-base-plus"
        local_only = self.local_files_only
        if local_only is None:
            local_only = Path(str(name)).expanduser().exists()
        model = AutoModel.from_pretrained(
            str(name),
            local_files_only=bool(local_only),
            output_hidden_states=True,
        )
        model.eval()
        return model

    def _load_wavlm_teacher(self) -> torch.nn.Module:
        if self._want_hf():
            return self._load_hf_teacher()
        try:  # pragma: no cover - optional dependency
            import torchaudio

            bundle = torchaudio.pipelines.WAVLM_BASE_PLUS
            return bundle.get_model()
        except Exception:
            # Fall back to the Hugging Face mirror of the same checkpoint.
            return self._load_hf_teacher()

    # -------------------------------------------------------------- module state
    def train(self, mode: bool = True) -> "FrozenSSLFeatureLoss":
        """Keep the frozen teacher permanently in evaluation mode."""
        super().train(False)
        teacher = getattr(self, "teacher", None)
        if teacher is not None:
            teacher.eval()
        teachers = getattr(self, "teachers", None)
        if teachers is not None:
            for child in teachers:
                child.eval()
        return self

    # ---------------------------------------------------------------- extraction
    def _extract(self, waveform: torch.Tensor) -> list[torch.Tensor]:
        teacher = self.teacher
        if teacher is None:
            raise RuntimeError("No single teacher is attached to this loss instance")
        if self.backend == "mock":
            return list(teacher(waveform))
        if self.backend == "wavlm_base_plus" and hasattr(teacher, "extract_features"):
            features = teacher.extract_features(waveform)
            if isinstance(features, torch.Tensor):
                return [features]
            return list(features)
        # Hugging Face AutoModel path.
        try:
            outputs = teacher(input_values=waveform, output_hidden_states=True)
        except TypeError:  # pragma: no cover - model-specific signature
            outputs = teacher(waveform, output_hidden_states=True)
        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is None:
            last = getattr(outputs, "last_hidden_state", None)
            if last is None:
                raise RuntimeError("SSL teacher did not return hidden states")
            return [last]
        return list(hidden_states)

    def _layer_indices(self, num_layers: int) -> list[int]:
        if num_layers <= 0:
            raise RuntimeError("SSL teacher returned no feature layers")
        if not self.layers:
            return list(range(num_layers))
        indices: list[int] = []
        for raw in self.layers:
            idx = int(raw)
            if idx < 0:
                idx = num_layers + idx
            idx = max(0, min(num_layers - 1, idx))
            indices.append(idx)
        return sorted(set(indices))

    def _extract_prediction(self, waveform: torch.Tensor) -> list[torch.Tensor]:
        if self.use_amp_bf16 and waveform.is_cuda:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                return self._extract(waveform)
        if self.use_grad_checkpoint and torch.is_grad_enabled() and waveform.requires_grad:
            return list(
                _grad_checkpoint(self._extract, waveform, use_reentrant=False)
            )
        return self._extract(waveform)

    # --------------------------------------------------------------------- loss
    def forward(
        self,
        pred: torch.Tensor,
        reference: torch.Tensor,
        scenarios: list[str] | tuple[str, ...] | None = None,
    ) -> torch.Tensor:
        if pred.ndim != 2:
            raise ValueError(
                f"Expected pred [batch, samples], got {tuple(pred.shape)}"
            )
        if reference.shape != pred.shape:
            raise ValueError(
                f"Shape mismatch: reference={tuple(reference.shape)} != pred={tuple(pred.shape)}"
            )
        total = int(pred.shape[-1])
        min_len = self.burn_in_samples + self.tail_exclude_samples + MIN_VALID_SAMPLES
        if total < min_len:
            raise ValueError(
                f"Sequence length {total} too short for SSL distillation; need at least {min_len}"
            )
        batch_size = int(pred.shape[0])
        if scenarios is None:
            active = torch.ones(batch_size, dtype=torch.bool, device=pred.device)
        else:
            scenario_list = [str(s) for s in scenarios]
            if len(scenario_list) != batch_size:
                raise ValueError(
                    f"scenarios length {len(scenario_list)} does not match batch size {batch_size}"
                )
            active = torch.tensor(
                [s in SSL_ACTIVE_SCENARIOS for s in scenario_list],
                dtype=torch.bool,
                device=pred.device,
            )

        zero = pred.sum() * 0.0
        if not bool(active.any().item()):
            return zero

        if self.backend == "multi":
            assert self.teachers is not None
            total_loss = zero
            for child in self.teachers:
                total_loss = total_loss + child(pred, reference, scenarios)
            return self.weight * total_loss

        valid = slice(
            self.burn_in_samples, total - self.tail_exclude_samples
        )
        pred_v = pred[active][:, valid].float()
        ref_v = reference[active][:, valid].float()

        pred_features = self._extract_prediction(pred_v)
        with torch.no_grad():
            ref_features = self._extract(ref_v)
        if len(pred_features) != len(ref_features):
            raise RuntimeError(
                "SSL teacher returned mismatched prediction/reference layer counts"
            )

        layer_losses: list[torch.Tensor] = []
        for idx in self._layer_indices(len(pred_features)):
            feat_pred = pred_features[idx]
            feat_ref = ref_features[idx].detach()
            if feat_pred.shape != feat_ref.shape:
                raise RuntimeError(
                    f"Layer {idx} feature mismatch: "
                    f"{tuple(feat_pred.shape)} != {tuple(feat_ref.shape)}"
                )
            l1_term = F.l1_loss(feat_pred, feat_ref)
            pred_flat = feat_pred.reshape(int(feat_pred.shape[0]), -1)
            ref_flat = feat_ref.reshape(int(feat_ref.shape[0]), -1)
            cosine = F.cosine_similarity(pred_flat, ref_flat, dim=1, eps=1e-8).mean()
            layer_losses.append(l1_term + self.cosine_weight * (1.0 - cosine))

        if not layer_losses:
            return zero
        return self.weight * torch.stack(layer_losses).mean()