"""Qwen2.5-Coder-7B-Instruct をローカルGPUで推論するスクリプト。

使い方:
    python inference.py --prompt "CSVの平均値と中央値を計算するプログラムを作って"
    python inference.py --file input/sample.py --output output/fixed_sample.py
    python inference.py --interactive      # モデルを1回だけロードして繰り返し対話
"""

import argparse
import os
import re
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "qwen2.5-coder-7b"

SYSTEM_PROMPT = """
あなたは熟練したソフトウェアエンジニアです。

Pythonを中心に、正確で読みやすく保守性の高い
プログラムを作成してください。

既存コードの修正では、既存仕様をできるだけ維持し、
問題点を修正してください。
"""

CODE_BLOCK_RE = re.compile(r"```[A-Za-z0-9_+-]*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str:
    """応答からコードブロックを抜き出す。複数あれば最も長いものを返す。
    コードブロックが無ければ、応答全体をそのまま返す。"""
    blocks = CODE_BLOCK_RE.findall(text)
    if not blocks:
        return text.strip() + "\n"
    return max(blocks, key=len).rstrip() + "\n"


class CoderModel:
    def __init__(self, model_path: Path):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPUが利用できません")

        # A10GはBF16対応。非対応GPUならFP16にフォールバック
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        # トークナイザーをロード
        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), local_files_only=True
        )

        print(f"Loading model ({dtype})...")
        common = dict(
            device_map="auto",
            low_cpu_mem_usage=True,
            local_files_only=True,
            use_kernels=False,
        )
        try:
            # 新しいTransformers (dtype引数)
            self.model = AutoModelForCausalLM.from_pretrained(
                str(model_path), dtype=dtype, **common
            )
        except TypeError:
            # 古いTransformers (torch_dtype引数)
            self.model = AutoModelForCausalLM.from_pretrained(
                str(model_path), torch_dtype=dtype, **common
            )

        self.model.eval()
        print("Model loaded.")
        print("GPU:", torch.cuda.get_device_name(0))

    def predict(self, prompt: str, max_new_tokens: int = 1024) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated = output[0][inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True)


def build_review_prompt(source: str) -> str:
    return f"""
以下のPythonコードをレビューし、
問題点を修正してください。

修正後のコード全体を提示してください。
説明文は不要で、コードだけを出力してください。

対象コード:

```python
{source}
```
"""


def save_result(result: str, output_path: Path) -> None:
    """抽出したコードを output_path に、生の応答を同名の .raw.txt に保存する。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    code = extract_code(result)
    output_path.write_text(code, encoding="utf-8")

    raw_path = output_path.with_suffix(".raw.txt")
    raw_path.write_text(result, encoding="utf-8")

    print("\nコード保存先:", output_path)
    print("生の応答    :", raw_path)


def run_interactive(model: CoderModel, output_path: Path, max_new_tokens: int) -> None:
    print("対話モード。終了するには空行か Ctrl+D を入力してください。")
    while True:
        try:
            prompt = input("\n指示> ").strip()
        except EOFError:
            break
        if not prompt:
            break
        result = model.predict(prompt, max_new_tokens)
        print("\n========== 推論結果 ==========\n")
        print(result)
        save_result(result, output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, help="モデルへの指示")
    parser.add_argument("--file", type=str, help="修正対象のPythonファイル")
    parser.add_argument("--output", type=str, default="output/generated.py")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument(
        "--interactive", action="store_true", help="モデルを1回ロードして繰り返し対話"
    )
    args = parser.parse_args()

    model = CoderModel(MODEL_PATH)
    output_path = Path(args.output)

    if args.interactive:
        run_interactive(model, output_path, args.max_new_tokens)
        return

    if args.file:
        source = Path(args.file).read_text(encoding="utf-8")
        prompt = build_review_prompt(source)
    elif args.prompt:
        prompt = args.prompt
    else:
        prompt = input("指示を入力してください: ")

    result = model.predict(prompt, args.max_new_tokens)

    print("\n========== 推論結果 ==========\n")
    print(result)
    save_result(result, output_path)


if __name__ == "__main__":
    main()