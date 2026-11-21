import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-0.6B-Base"


class LLMInference:
    def __init__(self, model_id: str = MODEL_ID):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto",
        )

        self.model.eval()

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
    ) -> str:
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
        ).to(self.model.device)

        outputs = self.model.generate(  # type: ignore
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        # Only decode newly generated tokens.
        new_tokens = outputs[0, inputs["input_ids"].shape[1] :]

        #         # 检查模型有没有生成 EOS
        #         eos_id = self.tokenizer.eos_token_id
        #
        #         print("Tokenizer EOS:", eos_id)
        #         print("Model EOS:", self.model.generation_config.eos_token_id)
        #         print("Generated length:", len(new_tokens))
        #         print("EOS generated:", eos_id in new_tokens.tolist())
        #         print("Last 20 token IDs:", new_tokens[-20:].tolist())
        #         print(
        #             "Last tokens decoded:",
        #             self.tokenizer.decode(
        #                 new_tokens[-20:],
        #                 skip_special_tokens=False,
        #             ),
        #         )

        print(f"Generated tokens: {len(new_tokens)} / {max_new_tokens}")
        print(f"Reached token limit: {len(new_tokens) >= max_new_tokens}")

        return self.tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        ).strip()
