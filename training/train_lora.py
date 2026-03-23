"""
LoRA fine-tune for Cast using Unsloth — optimized for 8GB VRAM.
Teaches Qwen3.5-35B-A3B to follow instructions properly.

Run from WSL:
  cd /mnt/c/Users/PC/OneDrive/Desktop/Stack/training
  ~/.krasis/venv/bin/python train_lora.py
"""

import json
import os

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH = "/home/pc/.krasis/models/Qwen3.5-35B-A3B"
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cast_examples.jsonl")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cast-lora-adapter")

LORA_R = 8            # low rank to save VRAM on 35B model
LORA_ALPHA = 16
BATCH_SIZE = 1
GRAD_ACCUM = 4
EPOCHS = 3
LR = 2e-4
MAX_SEQ_LEN = 512


def main():
    try:
        from unsloth import FastLanguageModel
        from trl import SFTTrainer, SFTConfig
        from datasets import Dataset
    except ImportError as e:
        print(f"\nMissing dependency: {e}")
        print("Install with: pip install unsloth")
        return

    print(f"Loading training data from {DATA_FILE}...")
    with open(DATA_FILE) as f:
        examples = [json.loads(line) for line in f if line.strip()]
    print(f"  {len(examples)} examples loaded")

    print(f"Loading model with Unsloth from {MODEL_PATH}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_PATH,
        max_seq_length=MAX_SEQ_LEN,
        load_in_4bit=True,
        dtype=None,  # auto-detect
    )

    print("Applying LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        use_gradient_checkpointing="unsloth",  # unsloth's optimized checkpointing
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    # Format with chat template
    def format_example(example):
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}

    dataset = Dataset.from_list(examples)
    dataset = dataset.map(format_example)

    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        weight_decay=0.01,
        warmup_steps=5,
        logging_steps=1,
        save_strategy="epoch",
        bf16=True,
        dataset_text_field="text",
        gradient_checkpointing=True,
        optim="adamw_8bit",
        report_to="none",
        max_seq_length=MAX_SEQ_LEN,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    print("\n── Starting LoRA training with Unsloth ──")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Effective batch size: {BATCH_SIZE * GRAD_ACCUM}")
    print(f"  Learning rate: {LR}")
    print(f"  LoRA rank: {LORA_R}")
    print(f"  Max sequence length: {MAX_SEQ_LEN}")
    print(f"  Output: {OUTPUT_DIR}")
    print()

    trainer.train()

    print(f"\nSaving adapter to {OUTPUT_DIR}...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("\n Done! Adapter saved.")
    print(f"  Location: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
