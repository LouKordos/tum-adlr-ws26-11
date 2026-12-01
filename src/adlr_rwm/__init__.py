# isaaclab_rl 3.0.0 calls ``wandb.util.generate_id()``, which wandb deprecated in 0.28 and
# removed in 0.29 (the project requires wandb>=0.31.0). Restore the alias so W&B logging works
# without patching the installed isaaclab_rl wheel, which ``uv sync`` would overwrite.
try:
    import wandb.util
    from wandb.sdk.lib.runid import generate_id as _wandb_generate_id

    if not hasattr(wandb.util, "generate_id"):
        wandb.util.generate_id = _wandb_generate_id
except ImportError:
    pass
