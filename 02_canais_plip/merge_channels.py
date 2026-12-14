#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
merge_channels.py
-----------------
Junta Canal 1 (com pKa) + Canal 2 (sem pKa) → CSV final com 2 canais.

Entrada:
  - Canal 1: complex_id, H_H_0, ..., pKa        (3840 features + pKa)
  - Canal 2: complex_id, ch2_H_H_0, ...          (3840 features, sem pKa)

Saída:
  - Merged:  complex_id, H_H_0, ..., ch2_H_H_0, ..., pKa
             (3840 ch1 + 3840 ch2 + pKa = 7681 colunas)

Uso:
  python merge_channels.py \
      --ch1_train train.csv \
      --ch2_train channel2_features_train.csv \
      --ch1_val val.csv \
      --ch2_val channel2_features_val.csv \
      --ch1_test test.csv \
      --ch2_test channel2_features_test.csv \
      --output_dir ./merged
"""

import pandas as pd
import argparse
import os
import sys


def merge_split(ch1_file, ch2_file, output_file, split_name):
    """
    Merge de um split: pega features do ch1 (sem pKa) + ch2, e recoloca pKa no final.
    """
    if not os.path.exists(ch1_file):
        print(f"  ✗ {split_name}: {ch1_file} não encontrado")
        return 0
    if not os.path.exists(ch2_file):
        print(f"  ✗ {split_name}: {ch2_file} não encontrado")
        return 0

    # Lê os dois CSVs
    ch1 = pd.read_csv(ch1_file, index_col=0)
    ch2 = pd.read_csv(ch2_file, index_col=0)

    # Normaliza index para lowercase
    ch1.index = ch1.index.astype(str).str.lower().str.strip()
    ch2.index = ch2.index.astype(str).str.lower().str.strip()

    # Garante prefixo ch2_ nas colunas do Canal 2
    if not ch2.columns[0].startswith('ch2_'):
        ch2.columns = ['ch2_' + c for c in ch2.columns]

    # --- Separa pKa do Canal 1 ---
    # Detecta a coluna de afinidade (pode ser 'pKa', 'affinity', 'pka', etc.)
    pka_col = None
    for candidate in ['pKa', 'pka', 'PKA', 'affinity', 'Affinity', 'AFFINITY']:
        if candidate in ch1.columns:
            pka_col = candidate
            break

    if pka_col is None:
        # Se não encontrou pelo nome, assume que é a ÚLTIMA coluna
        pka_col = ch1.columns[-1]
        print(f"  ⚠ Coluna de afinidade não identificada pelo nome, usando última: '{pka_col}'")

    pka_series = ch1[pka_col]
    ch1_features = ch1.drop(columns=[pka_col])

    # Adiciona prefixo ch1_ se as colunas ainda não têm
    if not ch1_features.columns[0].startswith('ch1_'):
        ch1_features.columns = ['ch1_' + c for c in ch1_features.columns]

    # --- Info sobre os dados ---
    n_ch1 = ch1_features.shape[1]
    n_ch2 = ch2.shape[1]
    print(f"  {split_name}:")
    print(f"    Canal 1: {len(ch1_features)} complexos, {n_ch1} features")
    print(f"    Canal 2: {len(ch2)} complexos, {n_ch2} features")

    # --- Encontra complexos em comum ---
    common = ch1_features.index.intersection(ch2.index)
    only_ch1 = ch1_features.index.difference(ch2.index)

    if len(common) == 0 and len(only_ch1) == 0:
        print(f"    ✗ Nenhum complexo para processar!")
        return 0

    # Para complexos sem ch2 (PLIP não gerou resultado): preenche com zeros
    if len(only_ch1) > 0:
        print(f"    {len(only_ch1)} complexos sem Canal 2 → preenchidos com zeros")
        zeros = pd.DataFrame(0.0, index=only_ch1, columns=ch2.columns)
        ch2 = pd.concat([ch2, zeros])

    # Usa todos os complexos do ch1 (que tem pKa)
    all_ids = ch1_features.index
    ch2_aligned = ch2.loc[all_ids]

    # --- Concatena: ch1_features + ch2_features + pKa ---
    merged = pd.concat([ch1_features.loc[all_ids], ch2_aligned], axis=1)
    merged['pKa'] = pka_series.loc[all_ids]

    # Remove linhas sem pKa (por segurança)
    merged = merged.dropna(subset=['pKa'])

    # --- Verificação ---
    n_total = len(merged.columns) - 1  # exclui pKa
    print(f"    Resultado: {len(merged)} complexos, {n_total} features + pKa")

    if n_ch1 != 3840:
        print(f"    ⚠ Canal 1 tem {n_ch1} features (esperado: 3840)")
    if n_ch2 != 3840:
        print(f"    ⚠ Canal 2 tem {n_ch2} features (esperado: 3840)")

    # --- Salva ---
    merged.index.name = 'complex_id'
    merged.to_csv(output_file, float_format="%.2f")
    print(f"    → {output_file}")

    return len(merged)


def main():
    parser = argparse.ArgumentParser(
        description="Junta Canal 1 (com pKa) + Canal 2 (sem pKa) → CSVs finais"
    )
    parser.add_argument("--ch1_train", required=True)
    parser.add_argument("--ch2_train", required=True)
    parser.add_argument("--ch1_val", required=True)
    parser.add_argument("--ch2_val", required=True)
    parser.add_argument("--ch1_test", required=True)
    parser.add_argument("--ch2_test", required=True)
    parser.add_argument("--output_dir", default="./merged")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("  Merge Canal 1 + Canal 2")
    print("=" * 60)
    print()

    total = 0
    total += merge_split(
        args.ch1_train, args.ch2_train,
        os.path.join(args.output_dir, "train_2ch.csv"), "Treino"
    )
    print()
    total += merge_split(
        args.ch1_val, args.ch2_val,
        os.path.join(args.output_dir, "val_2ch.csv"), "Validação"
    )
    print()
    total += merge_split(
        args.ch1_test, args.ch2_test,
        os.path.join(args.output_dir, "test_2ch.csv"), "Teste"
    )

    print()
    print("=" * 60)
    print(f"  Total: {total} complexos")
    print(f"  Saída: {args.output_dir}/{{train,val,test}}_2ch.csv")
    print(f"  Formato: 3840 (ch1) + 3840 (ch2) + pKa = 7681 colunas")
    print("=" * 60)


if __name__ == "__main__":
    main()
