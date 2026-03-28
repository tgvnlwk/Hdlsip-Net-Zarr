#!/usr/bin/env bash
set -euo pipefail

# ---------- 0️⃣ 环境变量 ----------
ROOT=/data/lw/
#mkdir -p $ROOT
cd $ROOT

# ---------- 1️⃣ 安装依赖 ----------
# conda
conda create -n kvp-lsi python=3.10 -y
conda activate kvp-lsi

# PyTorch (CUDA 11.8)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

# 代码 & 其它库
git clone https://github.com/rs-lsl/Kvp-lsi.git
cd Kvp-lsi
pip install -r requirements.txt
pip install einops tqdm xarray netcdf4 dask[complete] matplotlib seaborn pandas

# ---------- 2️⃣ 下载 WeatherBench‑2 ----------
mkdir -p $ROOT/weatherbench2/era5
cd $ROOT/weatherbench2/era5
# 如果你已有 gcloud，直接使用
gsutil -m cp -r gs://weatherbench2/era5/* .
# 若没有网络，可改用 aria2c 并行下载（自行准备 urls.txt）

# ---------- 3️⃣ 数据预处理 ----------
cd $ROOT/Hdlsip-Net-master
python scripts/create_split.py \
    --data_dir $ROOT/weatherbench2/era5 \
    --out_dir data/split \
    --train_years 2000-2017 \
    --val_years 2018-2019 \
    --test_years 2020

python scripts/preprocess.py \
    --split_dir data/split \
    --output_dir data/processed \
    --input_steps 5 \
    --lead_steps 60

# ---------- 4️⃣ 训练 ----------
cp config/base.yaml config/exp.yaml
#（在这里手动编辑 config/exp.yaml，或者使用 sed 替换关键字段）
sed -i "s|data.root:.*|data.root: \"$(pwd)/data/processed\"|g" config/exp.yaml
sed -i "s|epochs:.*|epochs: 65|g" config/exp.yaml
sed -i "s|batch_size:.*|batch_size: 32|g" config/exp.yaml
sed -i "s|lr:.*|lr: 2e-4|g" config/exp.yaml
sed -i "s|log_dir:.*|log_dir: \"$(pwd)/logs/kvp_lsi\"|g" config/exp.yaml

python scripts/train.py \
    --config config/exp.yaml \
    --gpus 2 \
    --precision 16

# ---------- 5️⃣ 推理 ----------
CKPT=$(ls logs/kvp_lsi/best.ckpt)
python scripts/infer.py \
    --config config/exp.yaml \
    --ckpt $CKPT \
    --output_dir results/prediction

# ---------- 6️⃣ 评价 ----------
python scripts/evaluate.py \
    --pred_dir results/prediction \
    --gt_dir data/processed/test \
    --metrics rmse acc \
    --output results/metrics.json

# ---------- 7️⃣ 打印结果 ----------
cat results/metrics.json | python -m json.tool

echo "✅ 复现完成！所有指标已保存在 results/metrics.json"
