"""The 14 settings of the paper's agent runs, as (policy changes, configuration file)."""

SETTINGS = {
    "qwen-32k_plain": ("qwen3.6-27b_32k", ["policy=plain"]),
    "qwen-32k_ram": ("qwen3.6-27b_32k", ["policy=ram"]),
    "qwen-32k_plain_forced": ("qwen3.6-27b_32k", ["policy=plain", "after_cut=answer"]),
    "qwen-32k_ram_forced": ("qwen3.6-27b_32k", ["policy=ram", "after_cut=answer"]),
    "qwen-32k_ram-recall": ("qwen3.6-27b_32k", ["policy=ram", "recall=true", "after_cut=answer"]),
    "qwen-32k_recency": ("qwen3.6-27b_32k", ["policy=recency", "after_cut=answer"]),
    "qwen-32k_summary": ("qwen3.6-27b_32k", ["policy=summary", "after_cut=answer"]),
    "qwen-32k_summary-ram-recall": ("qwen3.6-27b_32k", ["policy=summary", "recall=true", "after_cut=answer"]),
    "qwen-64k_ram": ("qwen3.6-27b_64k", []),
    "clm-setting_plain": ("qwen3.6-27b_clm-setting", ["policy=plain", "recall=false"]),
    "clm-setting_ram-recall": ("qwen3.6-27b_clm-setting", []),
    "minimax_full-agent": ("minimax-m2.5_196k", []),
    "minimax_ram-recall": ("minimax-m2.5_196k", ["focused_reading=false"]),
    "minimax_plain": ("minimax-m2.5_196k", ["policy=plain", "recall=false", "focused_reading=false"]),
}
# The simulated conversations are shorter than real ones. Windows this size give several resets per conversation.
SMALL = {
    "minimax-m2.5_196k": {"window": 24_000, "reset_at": 9_000},
    "qwen3.6-27b_64k": {"window": 34_000, "reset_at": 14_000},
}
SEEDS = range(12)
MAX_TURNS, MAX_TOKENS = 40, 60_000
