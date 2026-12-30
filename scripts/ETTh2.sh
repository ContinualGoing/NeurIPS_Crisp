#!/usr/bin/env bash

ma_type=cr
alpha=0.3
beta=0.3

datapatch=/root/autodl-tmp/decoder/dataset
model_name=Crisp
seq_len=96

mkdir -p "./logs/${ma_type}"

for pred_len in 96 192 336 720
do
  case "${pred_len}" in
    96)
      learning_rate=0.0001
      batch_size=64
      e_layers=3
      d_model=256
      dropout=0.1
      ;;

    192)
      learning_rate=0.0005
      batch_size=64
      e_layers=2
      d_model=64
      dropout=0.1
      ;;

    336)
      learning_rate=0.0003
      batch_size=64
      e_layers=2
      d_model=64
      dropout=0.1
      ;;

    720)
      learning_rate=0.0005
      batch_size=128
      e_layers=2
      d_model=64
      dropout=0.1
      ;;
  esac

  extra_args=(
    --e_layers "${e_layers}"
  )

  if [[ -n "${d_model}" ]]; then
    extra_args+=(
      --d_model "${d_model}"
    )
  fi

  if [[ -n "${dropout}" ]]; then
    extra_args+=(
      --dropout "${dropout}"
    )
  fi

  python -u run.py \
    --is_training 1 \
    --root_path "${datapatch}" \
    --data_path ETTh2.csv \
    --model_id "ETTh2_${pred_len}_${ma_type}" \
    --model "${model_name}" \
    --data ETTh2 \
    --features M \
    --seq_len "${seq_len}" \
    --pred_len "${pred_len}" \
    --enc_in 7 \
    --des Exp \
    --itr 1 \
    --batch_size "${batch_size}" \
    --learning_rate "${learning_rate}" \
    --lradj sigmoid \
    --ma_type "${ma_type}" \
    --alpha "${alpha}" \
    --beta "${beta}" \
    "${extra_args[@]}" \
    > "logs/${ma_type}/01${model_name}_ETTh2_${seq_len}_${pred_len}.log"

done
