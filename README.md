# Fine-Tuning TinyLlama for Sentiment Analysis

A project focused on fine-tuning a small language model to classify text sentiment as positive, negative, or neutral using consumer-grade hardware.

## Project Goal

I wanted to understand the full fine-tuning workflow through implementation: quantization, LoRA adapters, training configuration, and model evaluation.

## Hardware Constraints

Everything ran on a laptop with:
- NVIDIA RTX 4050 (6GB VRAM)
- Windows 11

With only 6GB VRAM, most LLMs won't load, let alone train. This constraint shaped every technical decision in the project.

## Model Selection

I chose TinyLlama (1.1B parameters) for the following reasons:
- Fits in 6GB VRAM when quantized to 4-bit
- Trains in minutes rather than hours
- Capable enough to learn classification tasks

Larger models like Llama 7B or Mistral 7B would require 8-10GB VRAM minimum with the same QLoRA setup.

## Technical Approach

- **Unsloth** for model loading and LoRA adapter management
- **QLoRA** (4-bit quantization + LoRA) to enable training within VRAM limits
- **200 training examples** across positive, negative, and neutral classes
- **400 training steps** with approximately 10 minutes of training time

The efficiency of LoRA allowed training only 0.41% of model parameters (4.5 million out of 1.1 billion) while keeping the base model frozen.

## Results

The fine-tuned model correctly classifies sentiment on unseen test data.

Sample outputs:
```
"I got a promotion today" → positive
"This product is terrible" → negative  
"The meeting is at 3pm" → neutral
```

Run `python evaluate.py` for detailed metrics including accuracy, F1 scores, and confusion matrix.

## Training Progress

Loss decreased consistently during training:
```
Step 10:  loss = 5.08
Step 50:  loss = 0.65
Step 100: loss = 0.29
Step 150: loss = 0.20
```

## Project Structure

```
├── train.py           # Training script
├── test.py            # Interactive testing
├── evaluate.py        # Metrics calculation
├── training_data      # Training data (200 examples)
├── sentiment_adapter/ # Saved LoRA weights
└── evaluation_results.json
```

## Setup

```bash
# Create environment
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install unsloth
pip install scikit-learn

# Train
python train.py

# Test interactively
python test.py

# Run evaluation
python evaluate.py
```

## Windows Configuration

If training fails with a `FileNotFoundError` related to long paths, enable Windows long path support:

1. Open Registry Editor
2. Navigate to `HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\FileSystem`
3. Set `LongPathsEnabled` to 1
4. Reboot

## Key Takeaways

- Version compatibility between PyTorch, CUDA, and training libraries requires careful management
- VRAM constraints can be addressed through quantization and parameter-efficient methods
- Training duration needs balancing: insufficient steps lead to underfitting, excessive steps to overfitting
- Task selection matters: classification aligns well with transformer strengths, algorithmic tasks like counting do not

## Potential Extensions

- Merge adapter weights into base model and export to GGUF format
- Attempt more complex tasks such as summarization or question answering
- Experiment with hyperparameters: LoRA rank, learning rate, batch size