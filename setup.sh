#!/bin/bash
# Creates .venv, downloads the public datasets and the two models (about 6 GB in total).
set -e; cd "$(dirname "$0")"; mkdir -p data models out
python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt
G=https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data
curl -fsSL $G/test.jsonl -o data/gsm_test.jsonl
curl -fsSL $G/train.jsonl -o data/gsm_train.jsonl
curl -fsSL https://huggingface.co/datasets/akariasai/PopQA/resolve/main/test.tsv -o data/popqa.tsv
curl -fsSL https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl -o data/dolly.jsonl
.venv/bin/hf download mlx-community/Qwen2.5-1.5B-Instruct-8bit --local-dir models/qwen1.5b-8bit
.venv/bin/hf download mlx-community/granite-4.0-h-tiny-4bit --local-dir models/granite4-h-tiny-4bit
