#!/usr/bin/env python
"""
prepare_2ch_hbond.py
--------------------
Cria CSVs de 2 canais (baseline + H-bond) a partir dos CSVs de 3 canais PLIP.

Remove as colunas ch2_* (hidrofóbico) e renomeia ch3_* → ch2_*,
permitindo reutilizar o script train_2channel.py sem modificação.

Uso:
  python prepare_2ch_hbond.py \
      -train train_3ch.csv \
      -val val_3ch.csv \
      -test test_3ch.csv \
      -outdir data_2ch_hbond/
"""

import os
import sys
import argparse
import pandas as pd


def process_csv(csv_path, output_path):
    df = pd.read_csv(csv_path, index_col=0)

    ch1_cols = [c for c in df.columns if c.startswith('ch1_')]
    ch2_cols = [c for c in df.columns if c.startswith('ch2_')]
    ch3_cols = [c for c in df.columns if c.startswith('ch3_')]

    # Identifica target
    target_col = None
    for candidate in ['pKa', 'affinity', 'pka']:
        if candidate in df.columns:
            target_col = candidate
            break

    if not ch1_cols:
        raise ValueError(f"Nenhuma coluna ch1_* em {csv_path}")
    if not ch3_cols:
        raise ValueError(f"Nenhuma coluna ch3_* em {csv_path}")

    # Renomeia ch3 → ch2
    rename_map = {}
    for col in ch3_cols:
        new_name = col.replace('ch3_', 'ch2_')
        rename_map[col] = new_name

    # Monta CSV: ch1 + ch3(renomeado para ch2) + pKa
    df_out = df[ch1_cols].copy()
    df_ch3_renamed = df[ch3_cols].rename(columns=rename_map)
    df_out = pd.concat([df_out, df_ch3_renamed], axis=1)

    if target_col:
        df_out[target_col] = df[target_col]

    df_out.to_csv(output_path, float_format="%.1f")
    return len(df_out), len(ch1_cols), len(ch3_cols)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Cria CSVs 2ch (baseline + H-bond) a partir de 3ch PLIP")
    parser.add_argument("-train", required=True, help="CSV 3ch de treino")
    parser.add_argument("-val", required=True, help="CSV 3ch de validação")
    parser.add_argument("-test", required=True, help="CSV 3ch de teste")
    parser.add_argument("-outdir", default="data_2ch_hbond", help="Diretório de saída")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("=" * 60)
    print("  PREPARAÇÃO 2ch (baseline + H-bond)")
    print("  Remove ch2 (hidrofóbico), renomeia ch3 → ch2")
    print("=" * 60)

    # Verificação prévia
    for name, path in [("Train", args.train), ("Val", args.val), ("Test", args.test)]:
        df_check = pd.read_csv(path, index_col=0, nrows=1)
        last_col = df_check.columns[-1]
        has_ch3 = any(c.startswith('ch3_') for c in df_check.columns)
        print(f"  {name}: última coluna = '{last_col}', ch3 = {'✓' if has_ch3 else '✗'}")
        if not has_ch3:
            print(f"  ERRO: {path} não contém colunas ch3_*")
            sys.exit(1)

    print()
    for name, path in [("Train", args.train), ("Val", args.val), ("Test", args.test)]:
        out_name = os.path.basename(path).replace("3ch", "2ch_hbond")
        out_path = os.path.join(args.outdir, out_name)
        n, n_ch1, n_ch3 = process_csv(path, out_path)
        print(f"  {name}: {n} complexos → {out_path}")
        print(f"    ch1: {n_ch1} cols + ch2(ex-ch3 hbond): {n_ch3} cols")

    print(f"\nPronto! CSVs em '{args.outdir}/'")
    print(f"Use train_2channel.py para treinar (mesmo script do 2ch hidrofóbico)")
