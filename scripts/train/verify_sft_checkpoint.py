import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from llm_post_training_lab.tokenization import load_tokenizer

BASE_MODEL = "Qwen/Qwen3-0.6B-Base"
ADAPTER = "experiments/runs/sft_lora/train"

tokenizer = load_tokenizer(ADAPTER)

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    dtype=torch.bfloat16,
    device_map="cuda",
    local_files_only=True,
)

model = PeftModel.from_pretrained(model, ADAPTER)
model.eval()

messages = [
    {
        "role": "user",
        "content": "Explain what supervised fine-tuning is in simple terms.",
    }
]

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
).to("cuda")

with torch.no_grad():
    output = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
    )

new_tokens = output[0][inputs["input_ids"].shape[1] :]
print(tokenizer.decode(new_tokens, skip_special_tokens=True))
