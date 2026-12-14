import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-0.6B-Base"


class LLMInference:
    def __init__(self, model_id: str = MODEL_ID, adapter_id: str | None = None):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        tokenizer_id = adapter_id or model_id
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            device_map="auto",
        )

        if adapter_id:
            self.model = PeftModel.from_pretrained(
                self.model,
                adapter_id,
            )

        self.model.eval()

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        repetition_penalty: float = 1.0,
    ) -> str:
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
        ).to(self.model.device)

        stop_ids = [
            self.tokenizer.convert_tokens_to_ids("<|im_end|>"),
            self.tokenizer.convert_tokens_to_ids("<|endoftext|>"),
        ]

        outputs = self.model.generate(  # type: ignore
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=repetition_penalty,
            eos_token_id=stop_ids,  # 注意 <|im_end|> 与 <|endoftext|> 不一致
            # pad_token_id=self.tokenizer.pad_token_id, # 目前多余
        )

        # Only decode newly generated tokens.
        new_tokens = outputs[0, inputs["input_ids"].shape[1] :]

        print(f"Generated tokens: {len(new_tokens)} / {max_new_tokens}")
        print(f"Reached token limit: {len(new_tokens) >= max_new_tokens}")
        hit_stop = new_tokens[-1].item() in stop_ids
        print(f"Stopped by EOS: {hit_stop}")

        return self.tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        ).strip()
