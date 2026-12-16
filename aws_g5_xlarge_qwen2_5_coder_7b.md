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

`~/my-coder/inference.py` に、プロジェクトの `inference.py` を配置する。**手元の `inference.py` が正**なので、ローカルPCから `scp` で転送するのが確実。

```bash
# ローカルPCで実行
scp -i your-key.pem inference.py ubuntu@YOUR_EC2_PUBLIC_IP:~/my-coder/
```

`scp` が使えない場合は、EC2上で `nano ~/my-coder/inference.py` を開き、以下の全文を貼り付けて `Ctrl+O` → Enter → `Ctrl+X` で保存する。

### `inference.py` の全文

````python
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
````

### スクリプトのポイント

- **モデルパス**：`inference.py` の場所を基準に `models/qwen2.5-coder-7b` を参照する。そのため、`inference.py` は `~/my-coder/` 直下に置くこと（置き場所を変えるとモデルが見つからなくなる）。
- **オフライン動作**：`HF_HUB_OFFLINE=1` を設定し、`local_files_only=True` でロードする。**インターネット経由での自動ダウンロードは行わない**ため、手順7でモデルを取得済みであることが前提。
- **dtype**：BF16が使えればBF16、使えなければFP16でロードする。A10GはBF16対応。
- **Transformersのバージョン差異**：新しい版の `dtype` 引数でロードし、`TypeError` になった場合は古い版の `torch_dtype` 引数で再試行する。また `use_kernels=False` を指定している。バージョンに起因するエラーが出る場合は、手順6の `pip install -U transformers` で更新する。
- **生成設定**：`do_sample=False`（決定的な出力）。`temperature` / `top_p` / `top_k` は警告回避のため `None` を明示している。
- **コード抽出**：応答内のコードブロックのうち**最も長い1つ**を `.py` に保存する。コードブロックが無ければ応答全体を保存する。複数ブロックの内容を確認したい場合は `.raw.txt` を見る。
- **入出力パス**：`--file` と `--output` は**カレントディレクトリ基準**の相対パス。必ず `~/my-coder` で実行すること。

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

> `input/` や `output/` はカレントディレクトリ基準の相対パスなので、必ず `~/my-coder` 直下で実行する。

### 9-1. コード生成

```bash
python inference.py \
  --prompt "PythonでCSVファイルを読み込み、平均値と中央値を計算するプログラムを作ってください。"
```

初回はモデルのロードに数十秒〜1分ほどかかる。

出力ファイル：

| ファイル | 内容 |
|---|---|
| `output/generated.py` | 応答中の最も長いコードブロックを抽出したもの（コードブロックが無ければ応答全体） |
| `output/generated.raw.txt` | モデルの生の応答 |

### 9-2. 既存コードの修正

修正対象を `input/sample.py` に置いて実行する。

```bash
python inference.py \
  --file input/sample.py \
  --output output/fixed_sample.py
```

出力ファイルとして `output/fixed_sample.py`（コード抽出済み）と `output/fixed_sample.raw.txt`（生応答）が保存される。

`--file` 指定時は、ファイルの内容を埋め込んだレビュー用プロンプト（「問題点を修正し、コードだけを出力」）が自動で組み立てられる。

### 9-3. 対話モード（モデルを再ロードしない）

```bash
python inference.py --interactive
```

指示を入力するたびに推論する。終了は空行か `Ctrl+D`。

> **注意**：対話モードでは、推論のたびに**同じ出力ファイル**（既定は `output/generated.py` と `output/generated.raw.txt`）を上書き保存する。結果を残したい場合は、次の指示を入力する前にファイルを退避するか、`--output` で別名を指定して起動し直す。
>
> ```bash
> python inference.py --interactive --output output/session1.py
> ```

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
- [ ] `inference.py` を `~/my-coder/` 直下に配置し、Python からモデルをロードできる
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

`inference.py` は `HF_HUB_OFFLINE=1` かつ `local_files_only=True` で動作するため、ファイルが欠けているとネットワークから補完されずにエラーになる。また、モデルは `inference.py` と同じ階層の `models/qwen2.5-coder-7b` に置く必要がある。

### `hf: command not found`

仮想環境が有効か確認する（`source .venv/bin/activate`）。それでも出る場合は、次を試す。

```bash
pip install -U huggingface_hub
```

### `TypeError` や `use_kernels` 関連のエラー

Transformersのバージョンが想定と合っていない可能性がある。更新して再実行する。

```bash
pip install -U transformers accelerate
```

### 生成結果が途中で切れる

`--max-new-tokens` を増やす（例：`--max-new-tokens 2048`）。
