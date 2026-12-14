# AWS g5.xlarge：Qwen2.5-Coder-7B 手動セットアップ〜推論手順

`setup.sh` を使わず、1ステップずつ手動で環境を構築してGPU推論を実行するまでの手順書。

| 項目 | 内容 |
|---|---|
| インスタンス | g5.xlarge（NVIDIA A10G 24GB / 4 vCPU / 16GiB） |
| OS | Ubuntu 22.04 / 24.04 |
| Python | 3.11 |
| モデル | Qwen/Qwen2.5-Coder-7B-Instruct（Safetensors / **BF16** でロード、約15GB） |
| ライブラリ | PyTorch / Transformers |

モデルページ：<https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct>

---

## 0. 事前準備（AWSコンソール）

- [ ] G系オンデマンドのvCPUクォータ引き上げが承認済み
- [ ] ルートボリュームを **50GB以上** で作成（8GBのままだと容量不足になる）
- [ ] セキュリティグループはSSH（22番）のみ許可し、接続元IPを制限（不要なポートは公開しない）
- [ ] 可能ならGPUドライバ入りのDeep Learning AMI（GPU対応）を選ぶ

---

## 1. SSH接続

```bash
ssh -i your-key.pem ubuntu@YOUR_EC2_PUBLIC_IP
```

---

## 2. GPUの確認

```bash
nvidia-smi
```

**確認ポイント**

- `NVIDIA A10G` と表示される
- 右上の `CUDA Version` をメモしておく（手順6で使う）

`nvidia-smi: command not found` や `No devices were found` の場合は、NVIDIAドライバが未導入。Deep Learning AMIで作り直すか、ドライバを導入してから進める。

---

## 3. ディスク空き容量の確認

```bash
df -h ~
```

空きが **30GB以上** あることを確認する（モデル約15GB＋PyTorch数GB）。

---

## 4. 作業ディレクトリの作成

```bash
mkdir -p ~/my-coder/{models,input,output}
cd ~/my-coder
```

構成：

```text
my-coder/
├── models/
├── input/
├── output/
└── inference.py   ← 手順8で作成・配置
```

---

## 5. Python仮想環境の作成（Python 3.11）

```bash
sudo apt update
sudo apt install -y \
    python3.11 \
    python3.11-venv \
    python3-pip \
    git

cd ~/my-coder
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

プロンプトの先頭に `(.venv)` が付けばOK。

> 以降の作業は、**新しいターミナルを開くたびに** `cd ~/my-coder && source .venv/bin/activate` を実行してから行う。

---

## 6. PyTorchとHugging Face関連ライブラリの導入

```bash
pip install torch
pip install transformers accelerate safetensors huggingface_hub
```

ドライバのCUDAバージョンが古い場合は、<https://pytorch.org/get-started/locally/>（Linux / Pip / Python / 利用するCUDA版）で、手順2で確認したCUDAバージョンに合うコマンドを選んで `pip install torch` の代わりに実行する。

### 動作確認

```bash
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
print("bf16 supported:", torch.cuda.is_bf16_supported())
PY
```

**期待する表示**

```text
cuda available: True
GPU: NVIDIA A10G
bf16 supported: True
```

`cuda available: False` の場合は「トラブルシューティング」を参照。

---

## 7. モデルのダウンロード

```bash
hf download Qwen/Qwen2.5-Coder-7B-Instruct \
  --local-dir ~/my-coder/models/qwen2.5-coder-7b
```

公開モデルなのでログインは不要。完了まで数分〜十数分かかる。

### 確認

```bash
du -sh ~/my-coder/models/qwen2.5-coder-7b
ls -lh ~/my-coder/models/qwen2.5-coder-7b
```

- 容量が約15GB
- `config.json`、`tokenizer.json`、`*.safetensors`（複数に分割されていてもOK）が存在する

---

## 8. 推論スクリプトの作成・配置

`~/my-coder/inference.py` を作成する（以下のサンプルコードを貼り付けて保存するか、ローカルPCから `scp` で転送する）。

```bash
nano ~/my-coder/inference.py
```

内容を貼り付けて `Ctrl+O` → Enter → `Ctrl+X` で保存。

### `inference.py` サンプルコード（BF16対応・生応答／コード分離出力・対話モード対応）

```python
import argparse
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "./models/qwen2.5-coder-7b"

SYSTEM_PROMPT = """あなたは熟練したソフトウェアエンジニアです。
Pythonを中心に、正確で読みやすく保守性の高いプログラムを作成してください。
既存コードの修正では、既存仕様をできるだけ維持し、問題点を修正してください。"""


def extract_code_block(text: str) -> str:
    """Markdownのコードブロックがあれば中身を抽出し、なければ全文を返す。"""
    pattern = r"```(?:python)?\s*\n(.*?)```"
    matches = re.findall(pattern, text, flags=re.DOTALL | re.IGNORECASE)
    if matches:
        return "\n\n".join(m.strip() for m in matches) + "\n"
    return text.strip() + "\n"


class CoderModel:
    def __init__(self, model_path: str):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPUが利用できません")

        self.dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )

        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
        )

        print(f"Loading model (dtype={self.dtype})...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=self.dtype,
            device_map="auto",
            low_cpu_mem_usage=True,
            local_files_only=True,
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
        )
        inputs = inputs.to(self.model.device)

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated = output[0][inputs["input_ids"].shape[-1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True)


def save_outputs(raw_text: str, output_file: str) -> None:
    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_path = out_path.with_suffix(".raw.txt")
    raw_path.write_text(raw_text, encoding="utf-8")

    code_text = extract_code_block(raw_text)
    out_path.write_text(code_text, encoding="utf-8")

    print(f"保存先 (コード): {out_path}")
    print(f"保存先 (生応答): {raw_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, help="モデルへの指示")
    parser.add_argument("--file", type=str, help="修正対象のPythonファイル")
    parser.add_argument("--output", type=str, default="output/generated.py", help="出力ファイルパス")
    parser.add_argument("--max-new-tokens", type=int, default=1024, help="最大生成トークン数")
    parser.add_argument("--interactive", action="store_true", help="対話モードで実行")
    args = parser.parse_args()

    model = CoderModel(MODEL_PATH)

    if args.interactive:
        print("対話モードを開始します（空行または Ctrl+D で終了）。")
        while True:
            try:
                user_prompt = input("\n指示 > ").strip()
            except EOFError:
                break
            if not user_prompt:
                break
            result = model.predict(user_prompt, max_new_tokens=args.max_new_tokens)
            print("\n========== 推論結果 ==========\n")
            print(result)
            save_outputs(result, args.output)
        return

    if args.file:
        source = Path(args.file).read_text(encoding="utf-8")
        prompt = (
            "以下のPythonコードをレビューし、問題点を修正してください。\n"
            "修正後のコード全体を提示してください。説明文は不要で、コードだけを出力してください。\n\n"
            f"対象コード:\n```python\n{source}\n```"
        )
    elif args.prompt:
        prompt = args.prompt
    else:
        prompt = input("指示を入力してください: ")

    result = model.predict(prompt, max_new_tokens=args.max_new_tokens)
    print("\n========== 推論結果 ==========\n")
    print(result)
    save_outputs(result, args.output)


if __name__ == "__main__":
    main()
```

配置の確認：

```bash
ls -lh ~/my-coder/inference.py
```

---

## 9. 推論の実行

```bash
cd ~/my-coder
source .venv/bin/activate
```

### 9-1. コード生成

```bash
python inference.py \
  --prompt "PythonでCSVファイルを読み込み、平均値と中央値を計算するプログラムを作ってください。"
```

初回はモデルのロードに数十秒〜1分ほどかかる。

出力ファイル：

| ファイル | 内容 |
|---|---|
| `output/generated.py` | コードブロックだけを抽出したもの |
| `output/generated.raw.txt` | モデルの生の応答 |

### 9-2. 既存コードの修正

修正対象を `input/sample.py` に置いて実行する。

```bash
python inference.py \
  --file input/sample.py \
  --output output/fixed_sample.py
```

出力ファイルとして `output/fixed_sample.py`（コード抽出済み）と `output/fixed_sample.raw.txt`（生応答）が保存される。

### 9-3. 対話モード（モデルを再ロードしない）

```bash
python inference.py --interactive
```

指示を入力するたびに推論する。終了は空行か `Ctrl+D`。

### 9-4. 生成コードの構文チェック

```bash
python -m py_compile output/generated.py && echo "構文OK"
```

> 生成コードは、必ず内容を確認し、テストしてから実行する。

---

## 10. 完了条件チェックリスト

- [ ] AWS g5.xlarge にSSH接続できる
- [ ] `nvidia-smi` で NVIDIA A10G を認識できる
- [ ] Python 3.11 仮想環境（`.venv`）を構築できる
- [ ] PyTorch から CUDA および BF16 を利用できる
- [ ] Hugging Face モデル（`qwen2.5-coder-7b`）をダウンロードできる
- [ ] Python からモデルをロードできる
- [ ] コード生成および既存コードの修正を実行できる
- [ ] 推論結果がファイル（`.py` / `.raw.txt`）に保存され、構文チェックが通る

---

## 11. GPU使用状況の確認（任意）

別のSSHターミナルで実行する。

```bash
watch -n 1 nvidia-smi
```

推論中に、GPU使用率とメモリ使用量（BF16の7Bで約16〜18GB）が上がっていればGPUで動作している。

---

## 12. セキュリティ・運用上の注意

- Hugging Faceから信頼できるモデルを取得する
- モデルファイルを不用意に外部（S3のパブリックバケット等）へ公開しない
- AIが生成したコードを無条件で自動実行しない（構文検査・テストを実施してから利用する）
- EC2のセキュリティグループでは、SSH（22番）以外の不要なポートを公開しない

---

## 13. 作業後の後片付け

- [ ] 作業が終わったらEC2インスタンスを**停止**する（インスタンス課金を止める）
- [ ] 停止してもEBSストレージの料金は継続する。環境が不要になったらボリューム（またはインスタンス）を削除する

---

## トラブルシューティング

### `torch.cuda.is_available()` が `False`

1. `nvidia-smi` が通るか確認する
2. PyTorchのCUDA版を確認する

   ```bash
   python -c "import torch; print(torch.version.cuda, torch.cuda.is_available())"
   ```

   `torch.version.cuda` が `None` の場合はCPU版が入っているので、pytorch.orgのコマンドで入れ直す。
3. ドライバのCUDAバージョンより新しいCUDA版PyTorchを入れていないか確認する

### `No space left on device`

```bash
df -h ~
```

ルートボリュームが小さい場合は、EBSを拡張する（コンソールで拡張後、`sudo growpart` と `sudo resize2fs` が必要）。

### GPUメモリ不足（`CUDA out of memory`）

- 入力コードを短くする
- `--max-new-tokens 512` にする
- 他のGPUプロセスを終了する（`nvidia-smi` で確認）

### モデルが見つからない

```bash
ls -lh ~/my-coder/models/qwen2.5-coder-7b
```

`config.json` と `*.safetensors` が存在するか確認する。途中で切れていたら、手順7のコマンドをもう一度実行すると続きからダウンロードされる。

### `hf: command not found`

仮想環境が有効か確認する（`source .venv/bin/activate`）。それでも出る場合は、次を試す。

```bash
pip install -U huggingface_hub
```

### 生成結果が途中で切れる

`--max-new-tokens` を増やす（例：`--max-new-tokens 2048`）。