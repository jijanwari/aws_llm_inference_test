# AWS g5.xlarge：コーディングAIモデルの導入・実行手順書

## 1. 目的

AWS EC2の `g5.xlarge` 上にHugging Faceのコーディングモデルを配置し、Pythonプログラムから直接GPU推論を実行する。

今回は、独自モデルが完成するまでの代替モデルとして、以下を使用する。

| 項目 | 内容 |
|---|---|
| AWSインスタンス | g5.xlarge |
| GPU | NVIDIA A10G 24GB |
| CPU | 4 vCPU |
| メモリ | 16GiB |
| OS | Ubuntu 22.04 / 24.04 |
| Python | 3.11 |
| 推論ライブラリ | PyTorch / Transformers |
| モデル | Qwen2.5-Coder-7B-Instruct |
| モデル形式 | Hugging Face Safetensors |
| 推論方式 | Pythonから直接ロード |

モデルページ：

https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct

※ このモデルはBF16形式の公開モデル。今回のサンプルではFP16でロードする。

---

## 2. AWSインスタンスへの接続

SSHでEC2に接続する。

```bash
ssh -i your-key.pem ubuntu@YOUR_EC2_PUBLIC_IP
```

GPUが認識されていることを確認する。

```bash
nvidia-smi
```

NVIDIA A10Gが表示されればOK。

---

## 3. 作業ディレクトリの作成

```bash
mkdir -p ~/my-coder
cd ~/my-coder

mkdir -p models
mkdir -p output
mkdir -p input
```

ディレクトリ構成：

```text
my-coder/
├── models/
├── input/
├── output/
└── inference.py
```

---

## 4. Python環境の構築

必要なパッケージをインストールする。

```bash
sudo apt update

sudo apt install -y \
    python3.11 \
    python3.11-venv \
    python3-pip \
    git
```

Python仮想環境を作成する。

```bash
cd ~/my-coder

python3.11 -m venv .venv

source .venv/bin/activate

python -m pip install --upgrade pip
```

以降の作業では、仮想環境を有効にしておく。

---

## 5. PyTorchのインストール

PyTorch公式ページから、環境に合ったCUDA対応インストールコマンドを確認する。

https://pytorch.org/get-started/locally/

選択項目：

- OS：Linux
- Package：Pip
- Language：Python
- Compute Platform：利用するCUDA対応版

表示されたコマンドを実行する。

続いてHugging Face関連ライブラリをインストールする。

```bash
pip install transformers accelerate safetensors huggingface_hub
```

インストール確認：

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

次のように表示されればOK。

```text
True
```

GPU名も確認する。

```bash
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

期待する表示：

```text
NVIDIA A10G
```

---

## 6. モデルのダウンロード

ダウンロード先を作成する。

```bash
mkdir -p ~/my-coder/models
```

Hugging Faceからモデルをダウンロードする。

```bash
hf download Qwen/Qwen2.5-Coder-7B-Instruct \
  --local-dir ~/my-coder/models/qwen2.5-coder-7b
```

公開モデルなので通常はログイン不要。

モデルのダウンロードには、モデルの容量に応じた時間とディスク容量が必要。

空き容量を確認する。

```bash
df -h ~
```

モデルの保存容量を確認する。

```bash
du -sh ~/my-coder/models/qwen2.5-coder-7b
```

ファイルを確認する。

```bash
ls -lh ~/my-coder/models/qwen2.5-coder-7b
```

以下のようなファイルが存在すればOK。

```text
config.json
generation_config.json
model.safetensors
tokenizer.json
tokenizer_config.json
```

※ 重みファイルは複数のsafetensorsに分割されている場合もある。

---

## 7. 推論プログラムの作成

`~/my-coder/inference.py` を作成する。

```python
import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_PATH = "./models/qwen2.5-coder-7b"

SYSTEM_PROMPT = """
あなたは熟練したソフトウェアエンジニアです。

Pythonを中心に、正確で読みやすく保守性の高い
プログラムを作成してください。

既存コードの修正では、既存仕様をできるだけ維持し、
問題点を修正してください。
"""


class CoderModel:

    def __init__(self, model_path):

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPUが利用できません")

        self.device = "cuda"

        print("Loading tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True
        )

        print("Loading model...")

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            low_cpu_mem_usage=True,
            local_files_only=True
        )

        self.model.eval()

        print("Model loaded.")
        print("GPU:", torch.cuda.get_device_name(0))

    def predict(self, prompt, max_new_tokens=1024):

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )

        inputs = inputs.to(self.model.device)

        with torch.inference_mode():

            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )

        generated = output[0][
            inputs["input_ids"].shape[-1]:
        ]

        return self.tokenizer.decode(
            generated,
            skip_special_tokens=True
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prompt",
        type=str,
        help="モデルへの指示"
    )

    parser.add_argument(
        "--file",
        type=str,
        help="修正対象のPythonファイル"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="output/generated.py"
    )

    args = parser.parse_args()

    model = CoderModel(MODEL_PATH)

    if args.file:

        source = Path(args.file).read_text(
            encoding="utf-8"
        )

        prompt = f"""
以下のPythonコードをレビューし、
問題点を修正してください。

修正後のコード全体を提示してください。
説明文は不要で、コードだけを出力してください。

対象コード:

```python
{source}
```
"""

    elif args.prompt:

        prompt = args.prompt

    else:

        prompt = input("指示を入力してください: ")

    result = model.predict(prompt)

    print("\n========== 推論結果 ==========\n")
    print(result)

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path.write_text(
        result,
        encoding="utf-8"
    )

    print("\n保存先:", output_path)


if __name__ == "__main__":
    main()
```

---

## 8. モデルの実行テスト

仮想環境を有効にする。

```bash
cd ~/my-coder
source .venv/bin/activate
```

### 8-1. コード生成

以下を実行する。

```bash
python inference.py \
  --prompt "PythonでCSVファイルを読み込み、平均値と中央値を計算するプログラムを作ってください。"
```

生成結果は次のファイルに保存される。

```text
output/generated.py
```

### 8-2. 既存コードの修正

修正対象のファイルを配置する。

```text
input/sample.py
```

以下を実行する。

```bash
python inference.py \
  --file input/sample.py \
  --output output/fixed_sample.py
```

修正結果：

```text
output/fixed_sample.py
```

---

## 9. GPU使用状況の確認

別のSSHターミナルを開いて実行する。

```bash
watch -n 1 nvidia-smi
```

以下を確認する。

- GPU使用率
- GPUメモリ使用量
- GPU温度
- 実行中のPythonプロセス

推論中にGPUが使用されていることを確認する。

---

## 10. トラブルシューティング

### CUDAが利用できない

```bash
nvidia-smi
```

GPUドライバーが正常に動作しているか確認する。

PyTorchのCUDA対応版がインストールされているか確認する。

```bash
python -c "import torch; print(torch.version.cuda); print(torch.cuda.is_available())"
```

### GPUメモリ不足

以下を試す。

- 入力コードの長さを短くする
- `max_new_tokens` を1024から512にする
- 他のGPUプロセスを終了する
- より小さいモデルを利用する

### モデルが見つからない

```bash
ls -lh ~/my-coder/models/qwen2.5-coder-7b
```

`config.json` と重みファイルが存在するか確認する。

### Pythonライブラリの確認

```bash
pip list
```

---

## 11. セキュリティ上の注意

- Hugging Faceから信頼できるモデルを取得する。
- モデルファイルを不用意に外部へ公開しない。
- 生成コードを無条件で自動実行しない。
- 生成コードは構文検査・テストを実施してから利用する。
- EC2のセキュリティグループでは、不要なポートを公開しない。

---

## 12. 今後の拡張

今回の環境をベースに、次のような拡張を予定する。

1. Hugging Faceモデルの切り替え機能
2. 独自PyTorchモデルへの切り替え
3. 複数ファイルのソースコード解析
4. Pythonプロジェクト全体の修正
5. 生成コードの自動テスト
6. 推論結果のログ保存
7. バッチ推論

将来的には、モデルの読み込み部分を共通インターフェース化し、モデルを交換しても推論処理の本体をできるだけ変更しない構成にする。

---

## 13. 最終的なディレクトリ構成

```text
my-coder/
│
├── .venv/
│
├── models/
│   └── qwen2.5-coder-7b/
│       ├── config.json
│       ├── model.safetensors
│       ├── tokenizer.json
│       └── ...
│
├── input/
│   └── sample.py
│
├── output/
│   ├── generated.py
│   └── fixed_sample.py
│
└── inference.py
```

## 完了条件

- [ ] AWS g5.xlargeに接続できる
- [ ] NVIDIA A10Gを認識できる
- [ ] Python仮想環境を構築できる
- [ ] PyTorchからCUDAを利用できる
- [ ] Hugging Faceモデルをダウンロードできる
- [ ] Pythonからモデルをロードできる
- [ ] コード生成を実行できる
- [ ] 既存コードの修正を実行できる
- [ ] 推論結果をファイルに保存できる

以上で、AWS g5.xlarge上のPythonによるコーディングAI推論環境の基本構築は完了。
