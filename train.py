from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from datasets import load_dataset
import os

print("🚀 Starting training script...")

model_name = "sshleifer/tiny-gpt2"

# Load tokenizer
print("📥 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# Load dataset
print("📄 Loading dataset...")
dataset = load_dataset("json", data_files="data.jsonl")

def format_example(example):
    text = ""
    for m in example["messages"]:
        if m["role"] == "user":
            text += "User: " + m["content"] + "\n"
        else:
            text += "Assistant: " + m["content"] + "\n"
    return {"text": text}

dataset = dataset.map(format_example)

def tokenize(example):
    tokens = tokenizer(example["text"], truncation=True, padding="max_length")
    tokens["labels"] = tokens["input_ids"].copy()  # 🔥 IMPORTANT FIX
    return tokens

dataset = dataset.map(tokenize)

# Load model
print("🤖 Loading model...")
model = AutoModelForCausalLM.from_pretrained(model_name)

# Training args
training_args = TrainingArguments(
    output_dir="output",
    per_device_train_batch_size=1,
    num_train_epochs=10,
    logging_steps=1,
    save_steps=5
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"]
)

print("🏋️ Training starting...")
trainer.train()

# Save model
save_path = "fine_tuned_model"

if not os.path.exists(save_path):
    os.makedirs(save_path)

model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)

print("✅ Training complete. Model saved at:", save_path)