#!/bin/bash
set -euo pipefail

for i in {1..10}; do
    dataset="kristencornelius/mm-food-100k-part${i}"
    kaggle datasets download "${dataset}" -p /tmp --unzip
done