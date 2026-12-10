"""DeepSeek-V4.1-Flash 结构对齐实现（随机初始化，不加载权重）。"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .attention import CSA2Attention
from .config import DeepseekV41FlashConfig
from .modules import DeepseekV41MoE, Engram, MHC, RMSNorm, VisionEncoder


class DeepseekV41DecoderLayer(nn.Module):
    def __init__(self, cfg: DeepseekV41FlashConfig, layer_id: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.cfg = cfg
        self.attn = CSA2Attention(cfg, layer_id)
        self.moe = DeepseekV41MoE(cfg)
        self.input_ln = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attn_ln = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mhc = MHC(cfg)
        self.is_decoder = layer_id >= cfg.num_encoder_layers
        self.has_engram = layer_id in cfg.engram_layer_ids

    def forward(
        self,
        x: torch.Tensor,
        streams: torch.Tensor,
        coeffs,
        *,
        token_ids: torch.Tensor,
        encoder_final: Optional[torch.Tensor],
        shared_cache: Dict[str, torch.Tensor],
        engram: Optional[Engram],
    ):
        a, b, c = coeffs
        # Single-Pass Mega-mHC：用上一层系数混合多流，再进 attention
        mixed = torch.einsum("btij,btjd->btid", a, streams)
        attn_in = self.input_ln(self.mhc.collapse(mixed))

        if self.attn.mode == "full" and self.is_decoder:
            shared_hidden = encoder_final if encoder_final is not None else attn_in
        else:
            shared_hidden = attn_in

        attn_out, shared_cache, attn_trace = self.attn(
            attn_in, shared_hidden=shared_hidden, cache=shared_cache
        )
        streams = self.mhc.mix(streams, a, b, c, attn_out)

        moe_in = self.post_attn_ln(self.mhc.collapse(streams))
        if self.has_engram and engram is not None:
            moe_in = engram(token_ids, moe_in)
        moe_out = self.moe(moe_in)
        streams = self.mhc.mix(streams, a, b, c, moe_out)

        x_out = self.mhc.collapse(streams)
        next_coeffs = self.mhc.predict(x_out)
        trace = {**attn_trace, "is_decoder": self.is_decoder, "engram": self.has_engram}
        return x_out, streams, next_coeffs, shared_cache, trace


class DeepseekV41Model(nn.Module):
    def __init__(self, cfg: DeepseekV41FlashConfig) -> None:
        super().__init__()
        self.cfg = cfg
        assert len(cfg.compress_ratios) >= cfg.num_hidden_layers
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_token_id)
        self.layers = nn.ModuleList(
            [DeepseekV41DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)]
        )
        self.engrams = nn.ModuleDict({str(i): Engram(cfg) for i in cfg.engram_layer_ids})
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mhc = MHC(cfg)
        self.vision = VisionEncoder(cfg)

    def forward_text(
        self,
        input_ids: torch.Tensor,
        vision_embeds: Optional[torch.Tensor] = None,
        image_positions: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, List[dict]]:
        cfg = self.cfg
        x = self.embed(input_ids)
        if vision_embeds is not None and image_positions is not None:
            for i, pos in enumerate(image_positions):
                x[:, pos, :] = vision_embeds[:, i, :]

        b, t, _ = x.shape
        streams = self.mhc.expand(x)
        coeffs = self.mhc.init_coeffs(b, t, x.device, x.dtype)
        shared_cache: Dict[str, torch.Tensor] = {}
        encoder_final: Optional[torch.Tensor] = None
        traces: List[dict] = []

        for layer in self.layers:
            key = str(layer.layer_id)
            engram = self.engrams[key] if key in self.engrams else None
            x, streams, coeffs, shared_cache, trace = layer(
                x,
                streams,
                coeffs,
                token_ids=input_ids,
                encoder_final=encoder_final,
                shared_cache=shared_cache,
                engram=engram,
            )
            traces.append(trace)
            if layer.layer_id == cfg.num_encoder_layers - 1:
                encoder_final = x
                # CED：encoder 结束，decoder Full 从 encoder_final 重建 global KV
                shared_cache = {}

        return self.norm(x), traces


class DeepseekV41NextN(nn.Module):
    """DSpark 挂载的 next-n 预测层（结构对齐 num_nextn_predict_layers）。"""

    def __init__(self, cfg: DeepseekV41FlashConfig) -> None:
        super().__init__()
        self.ln = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.head(self.proj(self.ln(hidden)))


class DeepseekV41ForCausalLM(nn.Module):
    """对齐 HF architectures: DeepseekV41ForCausalLM。"""

    def __init__(self, cfg: Optional[DeepseekV41FlashConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or DeepseekV41FlashConfig()
        self.model = DeepseekV41Model(self.cfg)
        self.lm_head = nn.Linear(self.cfg.hidden_size, self.cfg.vocab_size, bias=False)
        self.nextn_layers = nn.ModuleList(
            [DeepseekV41NextN(self.cfg) for _ in range(self.cfg.num_nextn_predict_layers)]
        )
        self.dspark_markov = nn.Linear(self.cfg.hidden_size, self.cfg.dspark_markov_rank, bias=False)
        self.dspark_conf = nn.Linear(self.cfg.hidden_size, 1, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        std = self.cfg.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def forward(
        self,
        input_ids: torch.Tensor,
        pixels: Optional[torch.Tensor] = None,
        image_positions: Optional[List[int]] = None,
        return_nextn: bool = False,
    ) -> Tuple[torch.Tensor, List[dict]]:
        vision_embeds = None
        if pixels is not None:
            vision_embeds = self.model.vision(pixels)
        hidden, traces = self.model.forward_text(
            input_ids, vision_embeds=vision_embeds, image_positions=image_positions
        )
        logits = self.lm_head(hidden)
        if return_nextn and len(self.nextn_layers) > 0:
            nextn_logits = [layer(hidden) for layer in self.nextn_layers]
            markov = self.dspark_markov(hidden)
            conf = self.dspark_conf(hidden)
            traces.append(
                {
                    "nextn": True,
                    "nextn_logits_shapes": [tuple(t.shape) for t in nextn_logits],
                    "markov_shape": tuple(markov.shape),
                    "conf_shape": tuple(conf.shape),
                }
            )
        return logits, traces
