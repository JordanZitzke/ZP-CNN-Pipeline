#!/usr/bin/env python
"""
analyze_sparsity.py
-------------------
Analisa a esparsidade dos dados em CSVs de features OnionNet.

Reporta:
  - Esparsidade global e por canal
  - Esparsidade por casca (shell)
  - Esparsidade por par atômico
  - Top features mais e menos esparsas

Uso:
  python analyze_sparsity.py -fn train_3ch.csv
  python analyze_sparsity.py -fn train.csv val.csv test.csv
"""

import argparse
import numpy as np
import pandas as pd
import sys


ELEMENTS = ["H", "C", "O", "N", "P", "S", "HAX", "DU"]
PAIRS = [f"{a}_{b}" for a in ELEMENTS for b in ELEMENTS]


def detect_channels(columns):
    """Detecta canais presentes no CSV pelos prefixos."""
    prefixes = {}
    for col in columns:
        for prefix in ['ch1_', 'ch2_', 'ch3_', 'chEN_', 'chPOL_']:
            if col.startswith(prefix):
                if prefix not in prefixes:
                    prefixes[prefix] = []
                prefixes[prefix].append(col)
                break
        else:
            # Sem prefixo = canal 1 sem prefixo
            if col not in ['pKa', 'affinity', 'pka']:
                if 'sem_prefixo' not in prefixes:
                    prefixes['sem_prefixo'] = []
                prefixes['sem_prefixo'].append(col)
    return prefixes


def analyze_csv(csv_path):
    """Analisa esparsidade de um CSV."""
    df = pd.read_csv(csv_path, index_col=0)

    # Remove coluna target
    target = None
    for t in ['pKa', 'affinity', 'pka']:
        if t in df.columns:
            target = t
            break
    if target:
        df = df.drop(columns=[target])

    n_samples = len(df)
    n_features = len(df.columns)
    total_cells = n_samples * n_features
    total_zeros = (df == 0).sum().sum()
    sparsity = total_zeros / total_cells * 100

    print(f"\n  {'─' * 60}")
    print(f"  Arquivo: {csv_path}")
    print(f"  {'─' * 60}")
    print(f"  Complexos: {n_samples}")
    print(f"  Features: {n_features}")
    print(f"  Células totais: {total_cells:,}")
    print(f"  Células zero: {total_zeros:,}")
    print(f"  Esparsidade global: {sparsity:.2f}%")

    # Por canal
    channels = detect_channels(df.columns)
    if len(channels) > 1 or 'sem_prefixo' not in channels:
        print(f"\n  Por canal:")
        print(f"  {'Canal':<16} {'Features':>8} {'Zeros':>12} {'Esparsidade':>12}")
        print(f"  {'-'*16} {'-'*8} {'-'*12} {'-'*12}")
        for prefix, cols in sorted(channels.items()):
            sub = df[cols]
            z = (sub == 0).sum().sum()
            total = sub.size
            sp = z / total * 100
            name = prefix.rstrip('_') if prefix != 'sem_prefixo' else 'ch1 (sem prefixo)'
            print(f"  {name:<16} {len(cols):>8} {z:>12,} {sp:>11.2f}%")

    # Por casca (agrega todos os canais)
    print(f"\n  Esparsidade por casca (top 10 mais densas / mais esparsas):")
    shell_sparsity = {}
    for col in df.columns:
        parts = col.split('_')
        shell_num = parts[-1] if parts[-1].isdigit() else None
        if shell_num is not None:
            shell_num = int(shell_num)
            if shell_num not in shell_sparsity:
                shell_sparsity[shell_num] = {'zeros': 0, 'total': 0}
            shell_sparsity[shell_num]['zeros'] += (df[col] == 0).sum()
            shell_sparsity[shell_num]['total'] += n_samples

    if shell_sparsity:
        shell_sp = [(s, d['zeros']/d['total']*100) for s, d in sorted(shell_sparsity.items())]

        # Mais densas (menor esparsidade)
        densest = sorted(shell_sp, key=lambda x: x[1])[:10]
        print(f"    Mais densas:")
        for s, sp in densest:
            dist = 1.0 + s * 0.5
            print(f"      Casca {s:>2} ({dist:.1f}-{dist+0.5:.1f}Å): {sp:.1f}% zeros")

        # Mais esparsas
        sparsest = sorted(shell_sp, key=lambda x: -x[1])[:10]
        print(f"    Mais esparsas:")
        for s, sp in sparsest:
            dist = 1.0 + s * 0.5
            print(f"      Casca {s:>2} ({dist:.1f}-{dist+0.5:.1f}Å): {sp:.1f}% zeros")

    # Por par atômico (agrega todas as cascas e canais)
    print(f"\n  Esparsidade por par atômico (top 10 mais densos / mais esparsos):")
    pair_sparsity = {}
    for col in df.columns:
        for pair in PAIRS:
            if f"_{pair}_" in f"_{col}" or col.startswith(pair + "_"):
                if pair not in pair_sparsity:
                    pair_sparsity[pair] = {'zeros': 0, 'total': 0}
                pair_sparsity[pair]['zeros'] += (df[col] == 0).sum()
                pair_sparsity[pair]['total'] += n_samples
                break

    if pair_sparsity:
        pair_sp = [(p, d['zeros']/d['total']*100) for p, d in pair_sparsity.items()]

        densest_p = sorted(pair_sp, key=lambda x: x[1])[:10]
        print(f"    Mais densos:")
        for p, sp in densest_p:
            print(f"      {p.replace('_','-'):<8}: {sp:.1f}% zeros")

        sparsest_p = sorted(pair_sp, key=lambda x: -x[1])[:10]
        print(f"    Mais esparsos:")
        for p, sp in sparsest_p:
            print(f"      {p.replace('_','-'):<8}: {sp:.1f}% zeros")

    return sparsity


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Análise de esparsidade de CSVs OnionNet")
    parser.add_argument("-fn", nargs='+', required=True, help="CSVs para analisar")
    args = parser.parse_args()

    print("=" * 60)
    print("  ANÁLISE DE ESPARSIDADE")
    print("=" * 60)

    results = []
    for csv_path in args.fn:
        sp = analyze_csv(csv_path)
        results.append((csv_path, sp))

    if len(results) > 1:
        print(f"\n  {'─' * 60}")
        print(f"  RESUMO")
        print(f"  {'─' * 60}")
        for path, sp in results:
            print(f"    {path}: {sp:.2f}% esparso")
