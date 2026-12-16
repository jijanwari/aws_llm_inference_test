# AWS g5.xlarge：Qwen2.5-Coder-7B を Docker コンテナで動かす手順

`inference.py` を Docker イメージ化し、GPU 付きコンテナで推論を実行するまでの手順書。実際に g5.xlarge 上で動作確認した内容に基づく。

| 項目 | 内容 |
|---|---|
| インスタンス | g5.xlarge（NVIDIA A10G 24GB） |
| OS | Ubuntu 24.04（22.04 でも可） |
| コンテナのベース | `python:3.11-slim` |
| モデル | Qwen/Qwen2.5-Coder-7B-Instruct（BF16、約15GB） |
| ライブラリ | PyTorch / Transformers |

## 方針

- **モデルはイメージに焼き込まない**。ホストに置いてボリュームマウントする（イメージが肥大化せず、モデル差し替えで再ビルドも不要）。
- イメージには Python + PyTorch + Transformers + `inference.py` だけを入れる。
- `models/` `input/` `output/` は実行時にマウントする。
- NVIDIA ドライバはホスト側にだけ必要。CUDA ランタイムは PyTorch の pip ホイールに同梱されるため、ベースイメージに CUDA は不要。

## ディレクトリ構成

```text
~/my-coder/
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── inference.py
├── models/qwen2.5-coder-7b/   ← ホストに置いてマウント
├── input/
└── output/
```

## 0. 事前準備（AWSコンソール）

- [ ] G系オンデマンドの vCPU クォータ引き上げが承認済み
- [ ] ルートボリュームは **50GB以上**（イメージ 8〜10GB ＋ モデル 15GB ＋ 余裕）
- [ ] セキュリティグループは SSH（22番）のみ許可し、接続元 IP を制限
- [ ] GPU ドライバ入りの Deep Learning AMI を推奨

## 1. ホストの準備

### 1-1. GPU とDockerの確認

```bash
nvidia-smi
docker --version
```

`NVIDIA A10G` が表示されること。

### 1-2. Docker のインストール（未導入の場合）

```bash
sudo apt update
sudo apt install -y docker.io
sudo usermod -aG docker $USER   # 反映のため再ログイン
```

### 1-3. NVIDIA Container Toolkit のインストール

```bash
# リポジトリ追加（既にキーリングがある場合は上書き確認に y）
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
  && curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt update
sudo apt install -y nvidia-container-toolkit
```

導入済みかどうかの確認：

```bash
dpkg -l | grep nvidia-container-toolkit
nvidia-ctk --version
```

> インストール後に `needrestart` が `Service restarts being deferred` と表示することがある。次の手順で Docker を再起動するので問題ない。

### 1-4. Docker に nvidia ランタイムを設定して再起動

```bash
docker ps    # 動作中のコンテナが無いことを確認（再起動で止まるため）

sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### 1-5. コンテナから GPU が見えるか確認

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

`NVIDIA A10G` が表示されれば準備完了。ホストのドライバのCUDAバージョンが、PyTorch ホイールのCUDAバージョン以上であれば動く（今回の環境はドライバ 595.x / CUDA 13.2 で問題なし）。

## 2. モデルのダウンロード

ホストに Python 環境を作らず、使い捨てコンテナで取得する。

```bash
mkdir -p ~/my-coder/{models,input,output}

docker run --rm \
  -v ~/my-coder/models:/models \
  python:3.11-slim \
  bash -c "pip install -q huggingface_hub && \
           hf download Qwen/Qwen2.5-Coder-7B-Instruct \
             --local-dir /models/qwen2.5-coder-7b"
```

- 数分〜十数分かかる。
- `hf` コマンドが無いと言われる場合は `huggingface-cli download` に置き換える。
- コンテナの root 権限で書き込むため、ファイルの所有者は root になる。読み取りだけなので推論には影響しない。削除時は `sudo` が必要。

確認：

```bash
du -sh ~/my-coder/models/qwen2.5-coder-7b    # 約15GB
ls -lh ~/my-coder/models/qwen2.5-coder-7b    # config.json, tokenizer.json, *.safetensors
```

## 3. ビルド用ファイルの作成

`~/my-coder/` に `inference.py` を置く（ローカルPCから転送する場合）。

```bash
# ローカルPCで実行
scp -i your-key.pem inference.py ubuntu@YOUR_EC2_PUBLIC_IP:~/my-coder/
```

以降は EC2 上で実行する。

```bash
cd ~/my-coder

cat > requirements.txt <<'EOF'
torch
transformers
accelerate
safetensors
huggingface_hub
EOF

cat > Dockerfile <<'EOF'
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY inference.py .

# 相対パス(input/ output/)がカレントディレクトリ基準なので WORKDIR=/app で動かす
ENTRYPOINT ["python", "inference.py"]
EOF

cat > .dockerignore <<'EOF'
models/
input/
output/
.venv/
__pycache__/
*.raw.txt
EOF
```

**ポイント**

- `.dockerignore` で `models/` を除外しないと、15GB のモデルがビルドコンテキストに含まれてしまう。
- `python:3.11-slim` を使うので、Ubuntu 22.04 で `python3.11` が apt で入らない問題（deadsnakes PPA が必要）を避けられる。
- 再現性を重視する場合は、動作確認できたバージョンに `requirements.txt` を固定する（`pip freeze` で確認できる）。

## 4. イメージのビルド

```bash
cd ~/my-coder
docker build -t my-coder:latest .
```

初回は PyTorch のダウンロードで数分かかる。イメージサイズは 8〜10GB 程度。

## 5. コンテナで推論を実行

### 5-1. コード生成

```bash
docker run --rm --gpus all \
  --user $(id -u):$(id -g) -e HOME=/tmp \
  -v $PWD/models:/app/models:ro \
  -v $PWD/input:/app/input:ro \
  -v $PWD/output:/app/output \
  my-coder:latest \
  --prompt "PythonでCSVファイルを読み込み、平均値と中央値を計算するプログラムを作ってください。"
```

モデルのロードに約2分かかる（今回の環境での実測：約1分55秒）。

出力：

| ファイル | 内容 |
|---|---|
| `output/generated.py` | 応答中の最も長いコードブロック |
| `output/generated.raw.txt` | モデルの生の応答 |

### 5-2. 既存コードの修正

```bash
docker run --rm --gpus all \
  --user $(id -u):$(id -g) -e HOME=/tmp \
  -v $PWD/models:/app/models:ro \
  -v $PWD/input:/app/input:ro \
  -v $PWD/output:/app/output \
  my-coder:latest \
  --file input/sample.py --output output/fixed_sample.py
```

### 5-3. 対話モード（モデルを再ロードしない）

```bash
docker run --rm -it --gpus all \
  --user $(id -u):$(id -g) -e HOME=/tmp \
  -v $PWD/models:/app/models:ro \
  -v $PWD/input:/app/input:ro \
  -v $PWD/output:/app/output \
  my-coder:latest \
  --interactive --output output/session1.py
```

対話モードでは推論のたびに同じ出力ファイルを上書きする。結果を残したい場合は `--output` で別名を指定して起動し直す。

### オプションの意味

| オプション | 役割 |
|---|---|
| `--rm` | 終了後にコンテナを自動削除 |
| `--gpus all` | GPU をコンテナに渡す |
| `--user $(id -u):$(id -g)` | `output/` のファイルが root 所有になるのを防ぐ |
| `-e HOME=/tmp` | 一般ユーザーでも書き込めるホームを指定 |
| `-v ...:ro` | モデルと入力を読み取り専用でマウント |
| `-it` | 対話モードに必要（標準入力とTTY） |

引数は `ENTRYPOINT`（`python inference.py`）の後ろにそのまま渡される。

## 6. 毎回長いコマンドを打たない工夫

### 6-1. シェルのエイリアス

```bash
cat >> ~/.bashrc <<'EOF'
alias coder='docker run --rm -it --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -v $HOME/my-coder/models:/app/models:ro -v $HOME/my-coder/input:/app/input:ro -v $HOME/my-coder/output:/app/output my-coder:latest'
EOF
source ~/.bashrc
```

```bash
coder --prompt "..."
coder --file input/sample.py --output output/fixed_sample.py
coder --interactive --output output/session1.py
```

> `-it` を含めているため、スクリプトやcronなど TTY が無い環境から呼ぶ場合は `-it` を外す。

### 6-2. docker-compose.yml

```yaml
services:
  coder:
    image: my-coder:latest
    build: .
    user: "${UID:-1000}:${GID:-1000}"
    environment:
      - HOME=/tmp
    volumes:
      - ./models:/app/models:ro
      - ./input:/app/input:ro
      - ./output:/app/output
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    stdin_open: true
    tty: true
```

```bash
docker compose run --rm coder --prompt "..."
docker compose run --rm coder --interactive
```

> `UID` は bash では変数として使えるが export されていないことがある。うまく反映されない場合は `export UID GID=$(id -g)` を事前に実行するか、`.env` に書く。

## 7. 生成コードの確認

```bash
python3 -m py_compile output/generated.py && echo "構文OK"
```

- 生成コードは、必ず内容を確認し、テストしてから実行する。
- 生成コードが `pandas` などに依存する場合、コンテナには入っていない。ホスト側（または別環境）で `pip install` する。

## 8. 出力品質のヒント

日本語の応答に中国語の単語が混ざることがある（Qwen 系でよく起きる）。`inference.py` の `SYSTEM_PROMPT` に次のような一文を足すと改善することが多い。

```text
回答は日本語のみで記述し、中国語を混ぜないでください。
```

プロンプトを変更したら、`inference.py` が `COPY` されているため **イメージの再ビルド**が必要。

```bash
docker build -t my-coder:latest .
```

## トラブルシューティング

| 症状 | 対処 |
|---|---|
| `could not select device driver "" with capabilities: [[gpu]]` | Container Toolkit 未導入、または `nvidia-ctk runtime configure` と Docker 再起動が未実施 |
| `CUDA GPUが利用できません` | `--gpus all` の付け忘れ。ホストのドライバが古く、PyTorch ホイールの CUDA 版に非対応の場合もある |
| モデルが見つからない | マウント先が `/app/models/qwen2.5-coder-7b` か、`config.json` があるか確認。`inference.py` は `HF_HUB_OFFLINE=1` で動くため、ファイルが欠けていてもネットから補完されない |
| `output/` がroot所有になる | `--user $(id -u):$(id -g)` を付けて実行する |
| `Permission denied`（HOME 関連） | `-e HOME=/tmp` を付ける |
| `No space left on device`（ビルド時） | `docker system prune` で不要イメージを削除、または EBS を拡張 |
| `CUDA out of memory` | `--max-new-tokens 512` にする、入力を短くする、他の GPU プロセスを終了する |
| `TypeError` や `use_kernels` 関連のエラー | Transformers のバージョン差異。`requirements.txt` を調整して再ビルド |
| 生成結果が途中で切れる | `--max-new-tokens 2048` など増やす |

## セキュリティ・運用上の注意

- AI が生成したコードを無条件で自動実行しない（構文検査・テストを実施してから利用する）。
- モデルファイルを S3 のパブリックバケットなどに公開しない。
- セキュリティグループは SSH（22番）以外の不要なポートを公開しない。
- 作業が終わったら EC2 インスタンスを**停止**する（インスタンス課金が止まる）。
- 停止中も EBS の料金は続く。不要になったらボリュームまたはインスタンスを削除する。

## 完了条件チェックリスト

- [ ] `nvidia-smi` で NVIDIA A10G を認識できる
- [ ] Docker と NVIDIA Container Toolkit が導入済み
- [ ] `docker run --gpus all ... nvidia-smi` で GPU がコンテナから見える
- [ ] モデルが `~/my-coder/models/qwen2.5-coder-7b` にある（約15GB）
- [ ] `docker build` でイメージ `my-coder:latest` が作成できる
- [ ] コンテナ上でモデルが BF16 でロードされ、推論が実行できる
- [ ] `output/generated.py` と `output/generated.raw.txt` が保存され、構文チェックが通る
