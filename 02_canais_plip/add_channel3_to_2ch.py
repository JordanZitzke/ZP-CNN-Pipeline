#!/usr/bin/env python
"""
add_channel3_to_2ch.py
-----------------------
Adiciona colunas do Canal 3 (H-bond) aos CSVs de 2 canais existentes,
gerando CSVs de 3 canais prontos para treinamento.

Entrada:
  - CSVs de 2 canais (ch1_* + ch2_* + pKa), já divididos em train/val/test
  - CSV do Canal 3 completo (ch3_*, todos os complexos)

Saída:
  - CSVs de 3 canais (ch1_* + ch2_* + ch3_* + pKa)

Uso:
  python add_channel3_to_2ch.py \
      -ch3 channel3_hbond_features.csv \
      -train train_2ch.csv \
      -val val_2ch.csv \
      -test test_2ch.csv \
      -outdir data_3ch/
"""

import argparse
import os
import pandas as pd


def merge_channel3(csv_2ch_path, ch3_df, output_path):
    """
    Faz join do CSV de 2 canais com as colunas ch3 por complex_id.
    Mantém pKa como última coluna.
    """
    df_2ch = pd.read_csv(csv_2ch_path, index_col=0)

    # Identifica coluna target
    target_col = None
    for candidate in ['pKa', 'affinity', 'pka']:
        if candidate in df_2ch.columns:
            target_col = candidate
            break

    # Separa target
    y = df_2ch[target_col] if target_col else None
    if target_col:
        df_2ch = df_2ch.drop(columns=[target_col])

    # Join com ch3 por index (complex_id)
    ch3_cols = [c for c in ch3_df.columns if c.startswith('ch3_')]
    ch3_subset = ch3_df[ch3_cols]

    # Merge
    df_3ch = df_2ch.join(ch3_subset, how='left')

    # Complexos sem dados PLIP de H-bond → preenche com 0
    missing = df_3ch[ch3_cols].isnull().any(axis=1).sum()
    if missing > 0:
        print(f"    {missing} complexos sem dados ch3 (preenchidos com 0)")
        df_3ch[ch3_cols] = df_3ch[ch3_cols].fillna(0.0)

    # Recoloca target no final
    if y is not None:
        df_3ch[target_col] = y

    df_3ch.to_csv(output_path, float_format="%.1f")
    return len(df_3ch), missing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Adiciona Canal 3 aos CSVs de 2 canais")
    parser.add_argument("-ch3", required=True, help="CSV com features do Canal 3")
    parser.add_argument("-train", required=True, help="CSV de treino (2 canais)")
    parser.add_argument("-val", required=True, help="CSV de validação (2 canais)")
    parser.add_argument("-test", required=True, help="CSV de teste (2 canais)")
    parser.add_argument("-outdir", default="data_3ch", help="Diretório de saída")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Carrega canal 3 completo
    print(f"Carregando Canal 3: {args.ch3}")
    ch3_df = pd.read_csv(args.ch3, index_col=0)
    ch3_cols = [c for c in ch3_df.columns if c.startswith('ch3_')]
    nz = int((ch3_df[ch3_cols] != 0).sum().sum())
    print(f"  {len(ch3_df)} complexos, {len(ch3_cols)} features, {nz} não-zero")

    # Processa cada split
    print(f"\nMerge com CSVs de 2 canais:")
    for name, path in [("Train", args.train), ("Val", args.val), ("Test", args.test)]:
        outpath = os.path.join(args.outdir, os.path.basename(path).replace("2ch", "3ch"))
        n, missing = merge_channel3(path, ch3_df, outpath)
        print(f"  {name}: {n} complexos → {outpath}")

    print(f"\nPronto! CSVs de 3 canais em '{args.outdir}/'")
    print(f"Próximo passo: treinar com train_3channel.py usando esses CSVs")
