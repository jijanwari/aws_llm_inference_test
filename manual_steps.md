# AWS g5.xlarge：Qwen2.5-Coder-7B 手動セットアップ〜推論手順

`setup.sh` を使わず、1ステップずつ手動で実行して推論するまでの手順。

| 項目 | 内容 |
|---|---|
| インスタンス | g5.xlarge（NVIDIA A10G 24GB / 4 vCPU / 16GiB） |
| OS | Ubuntu 22.04 / 24.04（標準のPythonを使用） |
| モデル | Qwen/Qwen2.5-Coder-7B-Instruct（BF16、約15GB） |
| ライブラリ | PyTorch / Transformers |

---

## 0. 事前準備（AWSコンソール）

- [ ] G系オンデマンドのvCPUクォータ引き上げが承認済み
- [ ] ルートボリュームを **50GB以上** で作成（8GBのままだと容量不足になる）
- [ ] セキュリティグループはSSH（22番）のみ許可し、接続元IPを制限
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
└── inference.py   ← 手順8で配置
```

---

## 5. Python仮想環境の作成

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip git

cd ~/my-coder
python3 -m venv .venv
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

ドライバが古い場合は、<https://pytorch.org/get-started/locally/> で、手順2で確認したCUDAバージョンに合うコマンドを選んで `pip install torch` の代わりに実行する。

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

## 8. 推論スクリプトの配置

作成済みの `inference.py` を `~/my-coder/` に置く。

**方法A：自分のPCからscpで転送する**

```bash
# ローカルPCで実行
scp -i your-key.pem inference.py ubuntu@YOUR_EC2_PUBLIC_IP:~/my-coder/
```

**方法B：EC2上で直接作成する**

```bash
nano ~/my-coder/inference.py
```

内容を貼り付けて `Ctrl+O` → Enter → `Ctrl+X` で保存。

配置の確認：

```bash
ls ~/my-coder/inference.py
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

### 9-3. 対話モード（モデルを再ロードしない）

```bash
python inference.py --interactive
```

指示を入力するたびに推論する。終了は空行か `Ctrl+D`。

### 9-4. 生成コードの構文チェック

```bash
python -m py_compile output/generated.py && echo "構文OK"
```

> 生成コードは、内容を確認し、テストしてから実行する。

---

## 10. GPU使用状況の確認（任意）

別のSSHターミナルで実行する。

```bash
watch -n 1 nvidia-smi
```

推論中に、GPU使用率とメモリ使用量（BF16の7Bで約16〜18GB）が上がっていればGPUで動作している。

---

## 11. 作業後の後片付け

- [ ] 作業が終わったらEC2インスタンスを**停止**する（課金を止める）
- [ ] 停止してもEBSの料金は継続する。不要になったらボリュームも削除する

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
