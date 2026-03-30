from transformers import AutoTokenizer, AutoModelForCausalLM
import os
import torch

model_path = "fine_tuned_model"

if not os.path.exists(model_path):
    print("❌ ERROR: Model folder not found!")
    print("👉 Run: python train.py first")
    exit()

print("📦 Loading fine-tuned model...")

tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)

device = torch.device("cpu")
model.to(device)

prompt = """User: Write a professional email for leave request
Assistant:
Dear Sir,

I would like to request leave due to personal reasons.

Thank you."""

inputs = tokenizer(prompt, return_tensors="pt").to(device)

print("✍️ Generating response...\n")

outputs = model.generate(
    **inputs,
    max_new_tokens=60,
    temperature=0.2,
    top_k=20,
    top_p=0.7,
    repetition_penalty=2.0,
    no_repeat_ngram_size=3,
    pad_token_id=tokenizer.eos_token_id,
    eos_token_id=tokenizer.eos_token_id
)

result = tokenizer.decode(outputs[0], skip_special_tokens=True)

# 🔥 MAIN FIX HERE
if "Thank you." in result:
    result = result.split("Thank you.")[0] + "Thank you."

print("✅ OUTPUT:\n")
print(result)