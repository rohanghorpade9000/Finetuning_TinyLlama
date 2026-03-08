"""
Test the fine-tuned word counting model.
This script loads the base model + trained adapter and runs interactive testing.
"""

import torch
from unsloth import FastLanguageModel

# ============================================================
# STEP 1: Load the base model
# ============================================================

print("Loading base model...")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/tinyllama-bnb-4bit",
    max_seq_length=512,
    load_in_4bit=True,
)

# ============================================================
# STEP 2: Load the trained LoRA adapter
# ============================================================

print("Loading fine-tuned adapter...")

# Load the adapter weights we saved during training
# This applies our fine-tuned weights on top of the base model
from peft import PeftModel
model = PeftModel.from_pretrained(model, "word_counter_adapter")

# ============================================================
# STEP 3: Set model to inference mode
# ============================================================

# for_inference optimizes the model for generation (not training)
FastLanguageModel.for_inference(model)

print("Model ready!\n")

# ============================================================
# STEP 4: Test with some examples
# ============================================================

# Test sentences to evaluate the model
test_sentences = [
"This burger tastes amazing!",
"The delivery arrived two hours late.",
"The meeting is scheduled for tomorrow morning.",
"I'm really happy with this purchase.",
"The movie was okay, nothing special."
]

print("=" * 50)
print("TESTING FINE-TUNED MODEL")
print("=" * 50)

for sentence in test_sentences:
    # Format prompt the same way we did during training
    prompt = f"<|user|>\nCount words: {sentence}\n<|assistant|>\n"
    
    # Tokenize: convert text to numbers the model understands
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    # Generate: model predicts the next tokens
    outputs = model.generate(
        **inputs,
        max_new_tokens=10,      # We only need a short response (a number)
        temperature=0.1,        # Low temperature = more deterministic output
        do_sample=True,
    )
    
    # Decode: convert numbers back to text
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract just the assistant's answer
    answer = response.split("<|assistant|>")[-1].strip()
    
    # Calculate actual word count for comparison
    actual_count = len(sentence.split())
    
    print(f"Input: \"{sentence}\"")
    print(f"Model says: {answer}")
    print("-" * 50)

# ============================================================
# STEP 5: Interactive mode
# ============================================================

print("\n" + "=" * 50)
print("INTERACTIVE MODE")
print("Type a sentence to count words. Type 'quit' to exit.")
print("=" * 50 + "\n")

while True:
    # Get user input
    user_input = input("Enter sentence: ")
    
    if user_input.lower() == 'quit':
        print("Goodbye!")
        break
    
    # Format and tokenize
    prompt = f"<|user|>\nCount words: {user_input}\n<|assistant|>\n"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    # Generate response
    outputs = model.generate(
        **inputs,
        max_new_tokens=10,
        temperature=0.1,
        do_sample=True,
    )
    
    # Decode and extract answer
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = response.split("<|assistant|>")[-1].strip()
    
    # Show result
    actual = len(user_input.split())
    print(f"Model: {answer}")