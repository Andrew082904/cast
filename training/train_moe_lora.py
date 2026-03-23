"""
Surgical MoE-aware LoRA training for Cast.

Streams expert weights from disk to GPU on demand — only the 8 active
experts per token (~32MB) instead of all 256 (~1.5GB). This is what
Krasis does with CUDA kernels; we do it in pure Python + safetensors.

Run from WSL:
  cd /mnt/c/Users/PC/OneDrive/Desktop/Stack/training
  ~/.krasis/venv/bin/python train_moe_lora.py
"""

import sys
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import gc
import json
import os
import types
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

MODEL_PATH = "/home/pc/.krasis/models/Qwen3.5-35B-A3B"
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cast_examples.jsonl")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cast-lora-adapter")

LORA_R = 4
LORA_ALPHA = 8
EPOCHS = 3
LR = 1e-4
MAX_SEQ_LEN = 256


# ── Straight-through gradient for frozen layers ─────────────────────────────

class StraightThrough(torch.autograd.Function):
    """
    Pass gradients through frozen MoE blocks as-if identity.
    Forward: returns the computed MoE output.
    Backward: passes gradient straight through (identity Jacobian).

    This avoids storing GPU activation memory for expert computation
    since we're not training experts — only attention LoRA weights.
    The gradient signal still flows from loss through the MoE blocks
    to reach the attention layers below.
    """
    @staticmethod
    def forward(ctx, x, result):
        return result

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


# ── Disk-streaming expert loader ────────────────────────────────────────────

class ExpertDiskLoader:
    """
    Memory-maps safetensors files and loads individual expert slices
    directly from disk to GPU. LRU VRAM cache keeps hot experts resident
    to avoid repeated disk reads (~4MB per slice, up to cache_budget_mb).
    """
    def __init__(self, model_path, weight_map, cache_budget_mb=1500):
        self.model_path = model_path
        self.weight_map = weight_map
        self._file_handles = {}
        # LRU VRAM cache: key=(layer,expert,type) -> tensor on GPU
        self._cache = {}
        self._cache_order = []  # oldest first
        self._cache_bytes = 0
        self._cache_budget = cache_budget_mb * 1024 * 1024
        self._hits = 0
        self._misses = 0

    def _get_handle(self, filename):
        if filename not in self._file_handles:
            path = os.path.join(self.model_path, filename)
            self._file_handles[filename] = safe_open(path, framework="pt")
        return self._file_handles[filename]

    def load_expert_slice(self, layer_idx, expert_idx, weight_type, device):
        key = (layer_idx, expert_idx, weight_type)

        # Cache hit — move to end (most recently used)
        if key in self._cache:
            self._hits += 1
            self._cache_order.remove(key)
            self._cache_order.append(key)
            return self._cache[key]

        # Cache miss — load from disk
        self._misses += 1
        weight_name = f"model.language_model.layers.{layer_idx}.mlp.experts.{weight_type}"
        filename = self.weight_map.get(weight_name)
        if filename is None:
            raise KeyError(f"Weight {weight_name} not found in index")

        handle = self._get_handle(filename)
        tensor = handle.get_slice(weight_name)[expert_idx].to(device, non_blocking=True)
        tensor_bytes = tensor.numel() * tensor.element_size()

        # Evict oldest until we have room
        while self._cache_bytes + tensor_bytes > self._cache_budget and self._cache_order:
            old_key = self._cache_order.pop(0)
            old_t = self._cache.pop(old_key)
            self._cache_bytes -= old_t.numel() * old_t.element_size()
            del old_t

        self._cache[key] = tensor
        self._cache_order.append(key)
        self._cache_bytes += tensor_bytes
        return tensor

    def cache_stats(self):
        total = self._hits + self._misses
        rate = self._hits / total * 100 if total else 0
        mb = self._cache_bytes / 1024 / 1024
        return f"{rate:.0f}% hit ({self._hits}/{total}), {mb:.0f}MB cached"

    def close(self):
        self._cache.clear()
        self._cache_order.clear()
        self._file_handles.clear()


def make_sparse_expert_forward(layer_idx, disk_loader, act_fn, num_experts, gpu_device):
    """
    Create a patched forward that streams expert weights from disk to GPU.
    Only loads the active experts (8 of 256).
    Hidden states arrive on CPU (from the router/shared_expert path) —
    we move them to GPU for expert computation, then return on CPU.
    """
    def sparse_forward(self, hidden_states, top_k_index, top_k_weights):
        with torch.no_grad():
            # Hidden states arrive on GPU (most weights are on GPU now)
            hidden_states_gpu = hidden_states.to(gpu_device)
            top_k_index_gpu = top_k_index.to(gpu_device)
            top_k_weights_gpu = top_k_weights.to(gpu_device)

            final_hidden_states = torch.zeros_like(hidden_states_gpu)

            expert_mask = F.one_hot(top_k_index_gpu, num_classes=num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

            for expert_idx_t in expert_hit:
                idx = expert_idx_t[0].item()
                if idx >= num_experts:
                    continue

                top_k_pos, token_idx = torch.where(expert_mask[idx])
                current_state = hidden_states_gpu[token_idx]

                gate_up_w = disk_loader.load_expert_slice(layer_idx, idx, 'gate_up_proj', gpu_device)
                down_w = disk_loader.load_expert_slice(layer_idx, idx, 'down_proj', gpu_device)

                gate, up = F.linear(current_state, gate_up_w).chunk(2, dim=-1)
                current_hidden_states = act_fn(gate) * up
                current_hidden_states = F.linear(current_hidden_states, down_w)
                current_hidden_states = current_hidden_states * top_k_weights_gpu[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

                del gate_up_w, down_w

        # StraightThrough: gradient passes through MoE as identity
        return StraightThrough.apply(hidden_states, final_hidden_states)

    return sparse_forward


def remove_hooks(module):
    """Remove accelerate hooks so we control the forward pass."""
    if hasattr(module, '_hf_hook'):
        if hasattr(module, '_old_forward'):
            module.forward = module._old_forward
        try:
            delattr(module, '_hf_hook')
        except Exception:
            pass


# ── LoRA ─────────────────────────────────────────────────────────────────────

class LoRALinear(nn.Module):
    def __init__(self, base, r=4, alpha=8):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        for p in base.parameters():
            p.requires_grad = False

        device = next(base.parameters()).device
        dtype = torch.bfloat16
        self.lora_A = nn.Parameter(torch.randn(base.in_features, r, device=device, dtype=dtype) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(r, base.out_features, device=device, dtype=dtype))

    def forward(self, x):
        # Auto-transfer: input may be on CPU, weights are on GPU
        x_dev = x.to(self.lora_A.device)
        base_out = self.base(x_dev)
        lora_out = (x_dev @ self.lora_A @ self.lora_B) * self.scale
        return base_out + lora_out


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    from transformers import AutoTokenizer, AutoModelForCausalLM

    print("Loading training data...")
    with open(DATA_FILE) as f:
        examples = [json.loads(line) for line in f if line.strip()]
    print(f"  {len(examples)} examples")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Tokenizing...")
    tokenized = []
    for ex in examples:
        text = tokenizer.apply_chat_template(ex["messages"], tokenize=False)
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LEN)
        tokenized.append(ids["input_ids"].squeeze(0))
    print(f"  {len(tokenized)} sequences, max len {max(len(t) for t in tokenized)}")

    # Load weight index
    print("Loading weight index...")
    with open(os.path.join(MODEL_PATH, "model.safetensors.index.json")) as f:
        weight_index = json.load(f)
    weight_map = weight_index["weight_map"]

    # Create disk loader
    disk_loader = ExpertDiskLoader(MODEL_PATH, weight_map)

    # Load model skeleton to meta (no actual weights loaded to RAM/VRAM)
    print("Loading model skeleton to meta device...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        device_map={"": "meta"},
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

    # Find text model layers
    text_model = model.model
    if hasattr(text_model, 'model'):
        text_model = text_model.model
    if hasattr(text_model, 'language_model'):
        text_model = text_model.language_model
    layers = text_model.layers

    # ── Manually load non-expert weights to GPU from safetensors ─────────
    print("Loading non-expert weights to GPU...")
    gpu_device = torch.device("cuda:0")
    loaded_params = 0
    loaded_bytes = 0

    # Open all safetensors files
    st_handles = {}
    for filename in set(weight_map.values()):
        path = os.path.join(MODEL_PATH, filename)
        st_handles[filename] = safe_open(path, framework="pt")

    # GPU budget (~3.3GB): self_attn(572MB) + shared_expert(246MB) + router(553MB) +
    # norms(1MB) + embed_tokens(970MB) + lm_head(970MB) = ~3,312MB
    # Leaves ~4.7GB for activations + expert streaming.
    # CPU only: linear_attn (1.9GB) — too big for GPU, and not a LoRA target.

    def _should_gpu(name):
        # Everything except linear_attn and experts goes to GPU
        if 'linear_attn' in name:
            return False
        if '.experts.gate_up_proj' in name or '.experts.down_proj' in name:
            return False
        if '.visual.' in name or 'mtp.' in name:
            return False
        return True

    for param_name, param in model.named_parameters():
        if not _should_gpu(param_name):
            continue
        # Skip vision model weights
        if '.visual.' in param_name or 'mtp.' in param_name:
            continue

        # Find the full weight name in the safetensors index
        # Model parameter names may differ from safetensors keys
        # Try common prefixes
        st_key = None
        for prefix in ['model.language_model.', 'model.', '']:
            candidate = prefix + param_name.replace('model.model.', '').replace('model.', '')
            if candidate in weight_map:
                st_key = candidate
                break

        if st_key is None:
            # Try the raw param name
            if param_name in weight_map:
                st_key = param_name
            else:
                continue

        filename = weight_map[st_key]
        handle = st_handles[filename]
        try:
            tensor = handle.get_tensor(st_key).to(gpu_device, dtype=torch.bfloat16)
            # Replace the meta parameter with the real one
            parts = param_name.split('.')
            module = model
            for part in parts[:-1]:
                module = getattr(module, part)
            setattr(module, parts[-1], nn.Parameter(tensor, requires_grad=False))
            loaded_params += 1
            loaded_bytes += tensor.numel() * tensor.element_size()
        except Exception as e:
            pass  # Skip weights we can't load (vision, etc)

    # Load remaining non-expert weights to CPU (linear_attn layers only)
    cpu_params = 0
    for param_name, param in list(model.named_parameters()):
        if param.device != torch.device('meta'):
            continue  # Already loaded to GPU above
        if '.visual.' in param_name or 'mtp.' in param_name:
            continue
        if '.experts.gate_up_proj' in param_name or '.experts.down_proj' in param_name:
            continue  # Experts stream from disk

        st_key = None
        for prefix in ['model.language_model.', 'model.', '']:
            candidate = prefix + param_name.replace('model.model.', '').replace('model.', '')
            if candidate in weight_map:
                st_key = candidate
                break
        if st_key is None and param_name in weight_map:
            st_key = param_name
        if st_key is None:
            continue

        filename = weight_map[st_key]
        if filename not in st_handles:
            continue
        handle = st_handles[filename]
        try:
            tensor = handle.get_tensor(st_key).to('cpu', dtype=torch.bfloat16)
            parts = param_name.split('.')
            module = model
            for part in parts[:-1]:
                module = getattr(module, part)
            setattr(module, parts[-1], nn.Parameter(tensor, requires_grad=False))
            cpu_params += 1
        except Exception:
            pass

    del st_handles
    gc.collect()
    print(f"  Loaded {cpu_params} parameters to CPU")

    # ── Fix buffers stuck on meta device ─────────────────────────────────
    # Rotary embeddings have inv_freq computed from config, not saved in safetensors.
    # GatedDeltaNet may have dt_bias/A_log as buffers. All meta buffers must move to CPU.
    print("  Fixing meta-device buffers...")
    text_config = getattr(model.config, 'text_config', model.config)
    meta_fixed = 0
    for mod_name, module in model.named_modules():
        # Rotary embedding: recompute inv_freq properly
        if hasattr(module, 'inv_freq'):
            buf = module.inv_freq
            if buf is not None and buf.device == torch.device('meta'):
                dim = buf.shape[0] * 2
                rope_theta = getattr(text_config, 'rope_theta', 1000000.0)
                inv_freq = 1.0 / (rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
                module.register_buffer('inv_freq', inv_freq.to(gpu_device), persistent=False)
                meta_fixed += 1
            if hasattr(module, 'original_inv_freq'):
                buf2 = module.original_inv_freq
                if buf2 is not None and buf2.device == torch.device('meta'):
                    module.register_buffer('original_inv_freq', inv_freq.clone().to(gpu_device), persistent=False)
                    meta_fixed += 1

        # Fix any other meta buffers (zero-init is safe for masks/caches)
        for buf_name, buf in module.named_buffers(recurse=False):
            if buf.device == torch.device('meta') and buf_name not in ('inv_freq', 'original_inv_freq'):
                buf_device = 'cpu' if 'linear_attn' in mod_name else gpu_device
                new_buf = torch.zeros(buf.shape, dtype=buf.dtype, device=buf_device)
                module.register_buffer(buf_name, new_buf, persistent=buf_name in module._buffers)
                meta_fixed += 1

    # Also check for any remaining meta parameters (should be only experts, which we gutted)
    meta_params = sum(1 for _, p in model.named_parameters() if p.device == torch.device('meta'))
    print(f"  Fixed {meta_fixed} meta buffers, {meta_params} meta params remaining (expert placeholders)")

    vram_used_mb = loaded_bytes // (1024 * 1024)
    vram_free = torch.cuda.mem_get_info(0)[0] // (1024 * 1024)
    print(f"  Loaded {loaded_params} parameters ({vram_used_mb} MB) to GPU")
    print(f"  VRAM free: {vram_free} MB")

    # ── SURGERY: Patch expert forward to stream from disk ────────────────
    print(f"\n── MoE Surgery ({len(layers)} layers) ──")

    patched = 0
    for i, layer in enumerate(layers):
        moe_block = getattr(layer, 'mlp', None)
        if moe_block is None or not hasattr(moe_block, 'experts'):
            continue

        experts = moe_block.experts

        # Remove accelerate hooks from the experts module
        remove_hooks(experts)

        # Get act_fn and num_experts before we gut the module
        act_fn = experts.act_fn
        num_experts = experts.num_experts

        # Replace the heavy 3D parameter tensors with empty placeholders
        # The patched forward will load from disk instead
        experts.gate_up_proj = nn.Parameter(torch.empty(0), requires_grad=False)
        experts.down_proj = nn.Parameter(torch.empty(0), requires_grad=False)

        # Bind the disk-streaming forward
        patched_fn = make_sparse_expert_forward(i, disk_loader, act_fn, num_experts, gpu_device)
        experts.forward = types.MethodType(patched_fn, experts)

        patched += 1

    gc.collect()
    torch.cuda.empty_cache()
    vram_free = torch.cuda.mem_get_info(0)[0] // (1024 * 1024)
    print(f"  Patched {patched} expert modules")
    print(f"  VRAM free after surgery: {vram_free} MB")

    # ── Apply LoRA to attention layers on GPU ────────────────────────────
    print(f"\n── Applying LoRA (r={LORA_R}) ──")

    lora_params = []
    applied = 0

    for i, layer in enumerate(layers):
        attn = getattr(layer, 'self_attn', None)
        if attn is None:
            continue  # Skip linear_attn layers, only LoRA full attention

        for proj_name in ['q_proj', 'v_proj']:
            orig = getattr(attn, proj_name, None)
            if orig is None or not isinstance(orig, nn.Linear):
                continue

            # Check if on GPU (not meta/cpu)
            try:
                device = next(orig.parameters()).device
                if device.type != 'cuda':
                    continue
            except StopIteration:
                continue

            lora = LoRALinear(orig, r=LORA_R, alpha=LORA_ALPHA)
            setattr(attn, proj_name, lora)
            lora_params.extend([lora.lora_A, lora.lora_B])
            applied += 1

    trainable = sum(p.numel() for p in lora_params)
    print(f"  Applied to {applied} projections")
    print(f"  Trainable params: {trainable:,}")

    if applied == 0:
        print("\nERROR: No LoRA adapters applied! Checking device placement...")
        for name, param in model.named_parameters():
            if 'self_attn' in name and ('q_proj' in name or 'v_proj' in name):
                print(f"  {name}: device={param.device}, shape={param.shape}")
        return

    # ── Patch linear_attn layers for CPU↔GPU transfer ──────────────────
    # Most weights are on GPU now. Only linear_attn (1.9GB) stays on CPU.
    # Data flow: hidden_states(GPU) → need CPU for linear_attn → back to GPU
    print("  Patching linear_attn for GPU↔CPU transfer...")

    for i, layer in enumerate(layers):
        lin_attn = getattr(layer, 'linear_attn', None)
        if lin_attn is not None:
            orig_fwd = lin_attn.forward
            def make_lin_wrapper(orig, _gpu=gpu_device):
                def wrapped(hidden_states, *args, **kwargs):
                    hidden_states = hidden_states.cpu()
                    new_kwargs = {}
                    for k, v in kwargs.items():
                        if isinstance(v, torch.Tensor):
                            new_kwargs[k] = v.cpu()
                        elif isinstance(v, tuple) and v and isinstance(v[0], torch.Tensor):
                            new_kwargs[k] = tuple(t.cpu() if isinstance(t, torch.Tensor) else t for t in v)
                        else:
                            new_kwargs[k] = v
                    new_args = tuple(a.cpu() if isinstance(a, torch.Tensor) else a for a in args)
                    result = orig(hidden_states, *new_args, **new_kwargs)
                    if isinstance(result, tuple):
                        result = tuple(r.to(_gpu) if isinstance(r, torch.Tensor) else r for r in result)
                    elif isinstance(result, torch.Tensor):
                        result = result.to(_gpu)
                    return result
                return wrapped
            lin_attn.forward = make_lin_wrapper(orig_fwd)

    # Freeze all, unfreeze LoRA
    for p in model.parameters():
        p.requires_grad = False
    for p in lora_params:
        p.requires_grad = True

    # ── Training ─────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(lora_params, lr=LR, weight_decay=0.01)

    print(f"\n── Training ──")
    print(f"  Epochs: {EPOCHS}, Examples: {len(tokenized)}, LR: {LR}")

    model.train()
    model.config.use_cache = False  # No KV caching during training
    if hasattr(text_model, 'gradient_checkpointing'):
        text_model.gradient_checkpointing = False

    for epoch in range(EPOCHS):
        total_loss = 0
        ok_count = 0

        for i, input_ids in enumerate(tokenized):
            optimizer.zero_grad()
            # Embeddings, norms, MoE routing, shared_expert all on CPU.
            # self_attn + LoRA on GPU. Expert streaming GPU↔disk.
            input_ids = input_ids.unsqueeze(0).to(gpu_device)

            try:
                # No autocast — all weights are already bfloat16,
                # and computation spans both CPU and GPU.
                outputs = model(input_ids=input_ids, labels=input_ids)
                loss = outputs.loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                optimizer.step()

                total_loss += loss.item()
                ok_count += 1

                if (i + 1) % 5 == 0 or i == 0:
                    vram = torch.cuda.mem_get_info(0)[0] // (1024 * 1024)
                    print(f"  [{epoch+1}/{EPOCHS}] {i+1}/{len(tokenized)} loss={loss.item():.4f} vram={vram}MB cache={disk_loader.cache_stats()}")

            except torch.cuda.OutOfMemoryError as e:
                print(f"  OOM at example {i+1}: {e}")
                optimizer.zero_grad()
                torch.cuda.empty_cache()
                gc.collect()
                continue
            except Exception as e:
                print(f"  Error at example {i+1}: {e}")
                import traceback
                traceback.print_exc()
                optimizer.zero_grad()
                torch.cuda.empty_cache()
                continue

            del outputs, loss
            if (i + 1) % 3 == 0:
                torch.cuda.empty_cache()

        avg = total_loss / max(ok_count, 1)
        print(f"  Epoch {epoch+1} done. Avg loss: {avg:.4f} ({ok_count}/{len(tokenized)} examples ok)")

    # ── Save ────────────────────────────────────────────────────────────
    print(f"\nSaving adapter to {OUTPUT_DIR}...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    lora_state = {}
    idx = 0
    for layer in layers:
        attn = getattr(layer, 'self_attn', None)
        if attn is None:
            continue
        for proj_name in ['q_proj', 'v_proj']:
            mod = getattr(attn, proj_name, None)
            if isinstance(mod, LoRALinear):
                lora_state[f"lora_{idx}_A"] = mod.lora_A.data.cpu()
                lora_state[f"lora_{idx}_B"] = mod.lora_B.data.cpu()
                idx += 1

    torch.save(lora_state, os.path.join(OUTPUT_DIR, "lora_weights.pt"))
    with open(os.path.join(OUTPUT_DIR, "lora_config.json"), "w") as f:
        json.dump({"r": LORA_R, "alpha": LORA_ALPHA, "targets": ["q_proj", "v_proj"], "count": idx}, f)

    print(f"  Saved {idx} LoRA modules")
    print("  DONE!")

    disk_loader.close()


if __name__ == "__main__":
    main()
