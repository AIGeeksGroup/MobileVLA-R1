"""Helpers shared by SFT, adapter merging and inference."""
AUX_MODULES = ('depth_tower', 'point_tower', 'depth_bridge', 'point_bridge')


def strip_adapter_prefix(key):
    prefix = 'base_model.model.'
    return key[len(prefix):] if key.startswith(prefix) else key


def auxiliary_buffers(model):
    # Exclude non-persistent caches such as attention indices.
    persistent = model.state_dict().keys()
    return {name: value.detach().cpu().clone() for name, value in model.named_buffers()
            if name in persistent and any(part in AUX_MODULES for part in name.split('.'))}


def load_non_lora(model, path):
    import torch
    state = torch.load(path, map_location='cpu', weights_only=True)
    state = {strip_adapter_prefix(k).replace(".base_layer.", "."): v for k, v in state.items()}
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise ValueError(f'Non-LoRA checkpoint contains unrecognized weights: {result.unexpected_keys}')
    if getattr(model.config, "use_pretrained_geometry", False):
        missing = [k for k in result.missing_keys if k.split(".")[0] in (*AUX_MODULES, "mm_projector")]
        if missing:
            raise ValueError(f"Incomplete geometry/projection checkpoint: {missing[:4]}")
    return result


def require_auxiliary_checkpoint(model):
    if any(getattr(model, name, None) is not None for name in AUX_MODULES):
        if not getattr(model.config, 'auxiliary_weights_file', None):
            raise ValueError('Export a full SFT checkpoint with depth/point weights before starting GRPO')


def policy_targets(model):
    """Exact module paths keep visual attention and language MLPs frozen."""
    import torch
    targets = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if name.startswith(("mm_projector.", "depth_bridge", "point_bridge")) or (
            name.startswith("llm.") and ".self_attn." in name
            and name.split(".")[-1] in {"q_proj", "k_proj", "v_proj", "o_proj"}
        ):
            targets.append(name)
    if not any(t.startswith("llm.") for t in targets) or not any(t.startswith("mm_projector.") for t in targets):
        raise ValueError("Expected LLaMA attention and multimodal linear projectors")
    return targets


def save_base_parameter(name, parameter):
    # The first stage adds new frozen projection bases. Reconstructing them
    # randomly at merge would change the learned policy even with identical LoRA.
    return parameter.requires_grad or strip_adapter_prefix(name).split(".")[0] in (*AUX_MODULES, "mm_projector")
