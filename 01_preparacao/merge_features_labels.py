#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Junta os CSVs de features com os labels (pKa) para gerar os arquivos
finais train.csv, val.csv e test.csv prontos para o train.py.

O generate_features.py gera CSVs com index = complex_id e colunas = features.
O pipeline_onionnet.py gera labels.csv com colunas: pdb_code, pKa, split, source.

Este script faz o merge pelo PDB code e adiciona a coluna 'pKa' (ou 'affinity').
"""

import pandas as pd
import argparse
import os
import sys


def merge_and_save(features_file, labels_df, output_file, split_name):
    """Merge de um arquivo de features com os labels correspondentes."""
    
    if not os.path.exists(features_file):
        print(f"  AVISO: {features_file} não encontrado, pulando {split_name}")
        return 0
    
    # Lê features (index = complex_id)
    features = pd.read_csv(features_file, index_col=0)
    
    # Normaliza os IDs para lowercase
    features.index = features.index.astype(str).str.lower().str.strip()
    
    # Filtra labels para este split
    labels_subset = labels_df.copy()
    labels_subset['pdb_code'] = labels_subset['pdb_code'].astype(str).str.lower().str.strip()
    labels_subset = labels_subset.set_index('pdb_code')
    
    # Merge: só mantém complexos que existem em AMBOS
    common = features.index.intersection(labels_subset.index)
    
    if len(common) == 0:
        print(f"  AVISO: Nenhum complexo em comum entre features e labels para {split_name}")
        # Mostra alguns IDs de cada para debug
        print(f"    Features IDs (primeiros 5): {list(features.index[:5])}")
        print(f"    Labels IDs (primeiros 5): {list(labels_subset.index[:5])}")
        return 0
    
    merged = features.loc[common].copy()
    
    # pKa como ÚLTIMA coluna (train.py faz X = df.values[:, :3840], 
    # então pKa precisa estar DEPOIS das 3840 features)
    pka_values = pd.to_numeric(labels_subset.loc[common, 'pKa'], errors='coerce')
    merged['pKa'] = pka_values
    merged = merged.dropna(subset=['pKa'])
    
    # Verificação: deve ter 3840 features + 1 pKa = 3841 colunas
    n_features = len(merged.columns) - 1  # exclui pKa
    if n_features != 3840:
        print(f"  AVISO: {split_name} tem {n_features} features (esperado: 3840)")
    
    # Salva com 2 casas decimais (preserva pKa, features são inteiros tipo 0.00)
    merged.index.name = 'complex_id'
    merged.to_csv(output_file, float_format="%.2f")
    
    print(f"  {split_name}: {len(merged)} complexos, {n_features} features, pKa como última coluna → {output_file}")
    return len(merged)


def main():
    parser = argparse.ArgumentParser(description="Junta features com labels para gerar CSVs finais")
    parser.add_argument("--features_train", type=str, required=True)
    parser.add_argument("--features_val", type=str, required=True)
    parser.add_argument("--features_test", type=str, required=True)
    parser.add_argument("--labels", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=".")
    args = parser.parse_args()
    
    # Lê labels
    labels = pd.read_csv(args.labels)
    print(f"  Labels carregados: {len(labels)} entradas")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    total = 0
    total += merge_and_save(
        args.features_train, labels,
        os.path.join(args.output_dir, "train.csv"), "Treino"
    )
    total += merge_and_save(
        args.features_val, labels,
        os.path.join(args.output_dir, "val.csv"), "Validação"
    )
    total += merge_and_save(
        args.features_test, labels,
        os.path.join(args.output_dir, "test.csv"), "Teste"
    )
    
    print(f"\n  Total: {total} complexos com features + labels")


if __name__ == "__main__":
    main()
