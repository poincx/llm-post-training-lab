import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-0.6B-Base"
DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    try:
        return DTYPE_MAP[dtype]
    except KeyError as exc:
        supported = ", ".join(sorted(DTYPE_MAP))
        raise ValueError(
            f"Unsupported dtype: {dtype!r}. Use one of: {supported}"
        ) from exc


class LLMInference:
    def __init__(
        self,
        model_id: str = MODEL_ID,
        adapter_id: str | None = None,
        dtype: str | torch.dtype = "bfloat16",
        device_map: str = "auto",
        revision: str | None = None,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = resolve_dtype(dtype)
        self.device_map = device_map
        self.revision = revision

        tokenizer_id = adapter_id or model_id
        tokenizer_revision = revision if tokenizer_id == model_id else None
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_id,
            revision=tokenizer_revision,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=self.dtype,
            device_map=self.device_map,
            revision=self.revision,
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
