"""
Fine-tuning TinyLlama to count words in a sentence.
This script loads the model, adds LoRA adapters, trains on examples, and saves the result.
"""

import torch
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import Dataset

# ============================================================
# STEP 1: Load the base model
# ============================================================

# FastLanguageModel.from_pretrained downloads and loads the model
# - model_name: which model to load (TinyLlama in 4-bit quantized format)
# - max_seq_length: maximum tokens the model can process at once
# - load_in_4bit: enables quantization (shrinks model to fit in 6GB VRAM)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/tinyllama-bnb-4bit",
    max_seq_length=512,
    load_in_4bit=True,
)

print("Base model loaded.")

# ============================================================
# STEP 2: Add LoRA adapters
# ============================================================

# get_peft_model attaches small trainable layers (adapters) to the model
# - r: rank of the adapter matrices (higher = more capacity, more memory)
# - target_modules: which layers to attach adapters to
# - lora_alpha: scaling factor for adapter outputs
# - lora_dropout: dropout rate (0 = no dropout)
# - bias: whether to train bias terms ("none" = don't train them)
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
)

print("LoRA adapters attached.")

# ============================================================
# STEP 3: Prepare training data
# ============================================================

# Each example shows the model: input -> desired output
# Format: <|user|>\n[input]\n<|assistant|>\n[output]
# We're teaching it to analyze sentiment, so inputs are sentences and outputs are sentiment labels (positive/negative/neutral)

from training_data import training_examples

# Convert list of dicts to a Hugging Face Dataset object
# The trainer expects this format
dataset = Dataset.from_list(training_examples)

print(f"Training dataset prepared: {len(training_examples)} examples")

# ============================================================
# STEP 4: Configure training parameters
# ============================================================

# TrainingArguments controls how training runs
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    dataset_text_field="text",  # which field in our data contains the text
    max_seq_length=512,
    
    args=TrainingArguments(
        # Batch size: how many examples to process at once
        # Smaller = less memory, slower training
        per_device_train_batch_size=2,
        
        # Gradient accumulation: simulate larger batches by accumulating gradients
        # Effective batch size = per_device_batch_size * gradient_accumulation_steps
        gradient_accumulation_steps=4,
        
        # Warmup: gradually increase learning rate at the start
        warmup_steps=5,
        
        # Total training steps (not epochs)
        max_steps=400,
        
        # Learning rate: how big the weight updates are
        # Too high = unstable, too low = slow learning
        learning_rate=2e-4,
        
        # Use 16-bit floating point for efficiency
        fp16=False,
        bf16=True,
        
        # Logging frequency
        logging_steps=10,
        
        # Where to save checkpoints
        output_dir="outputs",
        
        # Optimizer: adamw_8bit is memory efficient
        optim="adamw_8bit",
    ),
)

# ============================================================
# STEP 5: Train the model
# ============================================================

print("\nStarting training...")
print("=" * 50)

# This runs the training loop
# The model learns to map inputs to outputs based on our examples
trainer.train()

print("=" * 50)
print("Training complete!")

# ============================================================
# STEP 6: Save the fine-tuned adapter
# ============================================================

# Save only the LoRA adapter weights (small file, ~10-50MB)
# The base model weights are unchanged
model.save_pretrained("sentiment_adapter")
tokenizer.save_pretrained("sentiment_adapter")

print("\nAdapter saved to 'sentiment_adapter' folder.")
print("You can now run test.py to try your fine-tuned model.")