"""DeepSeek-V4.1-Flash 结构对齐参考实现（随机初始化）。"""

from .config import DeepseekV41FlashConfig, official_config
from .model import DeepseekV41ForCausalLM, DeepseekV41Model

__all__ = [
    "DeepseekV41FlashConfig",
    "DeepseekV41ForCausalLM",
    "DeepseekV41Model",
    "official_config",
]
