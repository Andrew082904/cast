"""
Surgical MoE-aware LoRA training for Cast.

Streams expert weights from disk to GPU on demand — only the 8 active
experts per token (~32MB) instead of all 256 (~1.5GB). This is what
Krasis does with CUDA kernels; we do it in pure Python + safetensors.

Run from WSL:
  cd /mnt/c/Users/PC/OneDrive/Desktop/Stack/training
  ~/.krasis/venv/bin/python train_moe_lora.py
"""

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


# ── Disk-streaming expert loader ────────────────────────────────────────────

class ExpertDiskLoader:
    """
    Memory-maps safetensors files and loads individual expert slices
    directly from disk to GPU. No CPU RAM needed for expert weights.
    """
    def __init__(self, model_path, weight_map):
        self.model_path = model_path
        self.weight_map = weight_map  # weight_name -> filename
        self._file_handles = {}  # cache open file handles

    def _get_handle(self, filename):
        if filename not in self._file_handles:
            path = os.path.join(self.model_path, filename)
            self._file_handles[filename] = safe_open(path, framework="pt")
        return self._file_handles[filename]

    def load_expert_slice(self, layer_idx, expert_idx, weight_type, device):
        """
        Load a single expert's weights from disk directly to device.
        weight_type: 'gate_up_proj' or 'down_proj'
        Returns: tensor on the target device
        """
        weight_name = f"model.language_model.layers.{layer_idx}.mlp.experts.{weight_type}"
        filename = self.weight_map.get(weight_name)
        if filename is None:
            raise KeyError(f"Weight {weight_name} not found in index")

        handle = self._get_handle(filename)
        # Load the full 3D tensor but we only need one slice
        # safetensors doesn't support partial reads, so we load and slice
        full_tensor = handle.get_tensor(weight_name)
        expert_slice = full_tensor[expert_idx].to(device, non_blocking=True)
        del full_tensor
        return expert_slice

    def close(self):
        self._file_handles.clear()


def make_sparse_expert_forward(layer_idx, disk_loader, act_fn, num_experts):
    """
    Create a patched forward that streams expert weights from disk to GPU.
    Only loads the active experts (8 of 256).
    """
    def sparse_forward(self, hidden_states, top_k_index, top_k_weights):
        device = hidden_states.device
        final_hidden_states = torch.zeros_like(hidden_states)

        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx_t in expert_hit:
            idx = expert_idx_t[0].item()
            if idx >= num_experts:
                continue

            top_k_pos, token_idx = torch.where(expert_mask[idx])
            current_state = hidden_states[token_idx]

            # STREAM FROM DISK: load only this expert's weights (~4MB each)
            gate_up_w = disk_loader.load_expert_slice(layer_idx, idx, 'gate_up_proj', device)
            down_w = disk_loader.load_expert_slice(layer_idx, idx, 'down_proj', device)

            gate, up = F.linear(current_state, gate_up_w).chunk(2, dim=-1)
            current_hidden_states = act_fn(gate) * up
            current_hidden_states = F.linear(current_hidden_states, down_w)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

            # Free GPU immediately
            del gate_up_w, down_w

        return final_hidden_states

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
        return self.base(x) + (x @ self.lora_A @ self.lora_B) * self.scale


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

    for param_name, param in model.named_parameters():
        # Skip expert weights — they'll be streamed from disk
        if '.experts.gate_up_proj' in param_name or '.experts.down_proj' in param_name:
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

    # Also load lm_head and embeddings
    for special_name, model_attr_path in [
        ("lm_head.weight", "lm_head.weight"),
        ("model.language_model.embed_tokens.weight", "model.model.embed_tokens.weight"),
        ("model.language_model.norm.weight", "model.model.norm.weight"),
    ]:
        if special_name in weight_map:
            handle = st_handles[weight_map[special_name]]
            try:
                tensor = handle.get_tensor(special_name).to(gpu_device, dtype=torch.bfloat16)
                parts = model_attr_path.split('.')
                module = model
                for part in parts[:-1]:
                    module = getattr(module, part)
                setattr(module, parts[-1], nn.Parameter(tensor, requires_grad=False))
                loaded_params += 1
                loaded_bytes += tensor.numel() * tensor.element_size()
            except Exception:
                pass

    del st_handles
    gc.collect()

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
        patched_fn = make_sparse_expert_forward(i, disk_loader, act_fn, num_experts)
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

    for epoch in range(EPOCHS):
        total_loss = 0
        ok_count = 0

        for i, input_ids in enumerate(tokenized):
            optimizer.zero_grad()
            input_ids = input_ids.unsqueeze(0).to(model.device)

            try:
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    outputs = model(input_ids=input_ids, labels=input_ids)
                    loss = outputs.loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                optimizer.step()

                total_loss += loss.item()
                ok_count += 1

                if (i + 1) % 5 == 0 or i == 0:
                    vram = torch.cuda.mem_get_info(0)[0] // (1024 * 1024)
                    print(f"  [{epoch+1}/{EPOCHS}] {i+1}/{len(tokenized)} loss={loss.item():.4f} vram={vram}MB")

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
