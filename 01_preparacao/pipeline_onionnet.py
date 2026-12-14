#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline completo para preparação de complexos OnionNet.

Etapas:
    1. Lê os INDEX do PDBbind v2020 (general + refined)
    2. Filtra IC50 e opcionalmente medições inexatas
    3. Remove complexos do CASF-2016 (test set)
    4. Faz o split: 1000 do refined → validação, restante → treino
    5. Prepara os PDBs (converte ligante + combina com proteína)
    6. Gera arquivos .dat (caminhos) e .csv (labels com pKa)

Uso:
    python pipeline_onionnet.py \\
        --merge_data /caminho/para/MERGE_DATA \\
        --casf_dir /caminho/para/CASF-2016/coreset \\
        --index_general INDEX_general_PL_data.2020 \\
        --index_refined INDEX_refined_data.2020 \\
        --output_dir /caminho/para/saida \\
        --mode strict   # ou 'relaxed'

Modos:
    strict  → remove IC50 E medições inexatas (~, <, >)
    relaxed → remove IC50, mas mantém Ki/Kd inexatos
"""

import os
import sys
import re
import random
import subprocess
import shutil
import argparse
import csv
from collections import OrderedDict
from tqdm import tqdm


# =============================================================================
# 1. PARSING DOS INDEX FILES
# =============================================================================

def parse_index_data(index_file):
    """
    Lê um INDEX_*_data.* do PDBbind.
    Formato: PDB_code  resolution  year  -logKd/Ki  Kd/Ki_string  //  ref  (ligand)
    
    Retorna: dict { pdb_code: { 'pka': float, 'binding_raw': str, 'measure_type': str } }
      measure_type: 'Ki', 'Kd', ou 'IC50'
      binding_raw: string original ex: 'Ki=400mM', 'IC50~20mM', 'Kd<10uM'
    """
    data = {}
    with open(index_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            parts = line.split()
            if len(parts) < 5:
                continue
            
            pdb_code = parts[0].lower()
            try:
                pka = float(parts[3])
            except ValueError:
                continue
            
            binding_raw = parts[4]  # ex: Ki=400mM, IC50=355mM, Kd~23mM
            
            # Determina tipo de medição
            if binding_raw.startswith('IC50'):
                measure_type = 'IC50'
            elif binding_raw.startswith('Ki'):
                measure_type = 'Ki'
            elif binding_raw.startswith('Kd'):
                measure_type = 'Kd'
            else:
                measure_type = 'unknown'
            
            # Determina se é exato (=) ou inexato (~, <, >)
            is_exact = '=' in binding_raw and '~' not in binding_raw and '<' not in binding_raw and '>' not in binding_raw
            # Caso especial: "<=" conta como inexato
            if '<=' in binding_raw:
                is_exact = False
            
            data[pdb_code] = {
                'pka': pka,
                'binding_raw': binding_raw,
                'measure_type': measure_type,
                'is_exact': is_exact
            }
    
    return data


def get_casf_codes(casf_dir):
    """Lê os PDB codes do CASF a partir dos nomes de subpastas."""
    if not os.path.isdir(casf_dir):
        print(f"ERRO: Diretório CASF não encontrado: {casf_dir}")
        sys.exit(1)
    
    codes = set()
    for d in os.listdir(casf_dir):
        full = os.path.join(casf_dir, d)
        if os.path.isdir(full) and len(d) == 4:
            codes.add(d.lower())
    
    return codes


# =============================================================================
# 2. FILTRAGEM E SPLIT
# =============================================================================

def filter_and_split(general_data, refined_data, casf_codes, mode='strict', 
                     n_val=1000, seed=42):
    """
    Filtra e divide os dados.
    
    Args:
        general_data: dict do parse_index_data (general)
        refined_data: dict do parse_index_data (refined)
        casf_codes: set de PDB codes do CASF
        mode: 'strict' (remove inexatos) ou 'relaxed' (mantém inexatos Ki/Kd)
        n_val: número de complexos para validação (do refined)
        seed: seed para reproducibilidade
    
    Returns:
        train_codes, val_codes, test_codes, labels (dict pdb→pka)
    """
    
    # --- Test set: CASF ---
    test_codes = casf_codes.copy()
    
    # --- Filtrar general: remover IC50 ---
    general_filtered = {}
    for pdb, info in general_data.items():
        # Remove IC50
        if info['measure_type'] == 'IC50':
            continue
        # Em modo strict, remove também inexatos
        if mode == 'strict' and not info['is_exact']:
            continue
        # Remove se está no CASF
        if pdb in test_codes:
            continue
        general_filtered[pdb] = info
    
    # --- Refined (já não tem IC50, mas filtra CASF e inexatos) ---
    refined_filtered = {}
    for pdb, info in refined_data.items():
        if mode == 'strict' and not info['is_exact']:
            continue
        if pdb in test_codes:
            continue
        refined_filtered[pdb] = info
    
    # --- Split: 1000 do refined → validação ---
    refined_codes_list = sorted(refined_filtered.keys())
    random.seed(seed)
    random.shuffle(refined_codes_list)
    
    val_codes = set(refined_codes_list[:n_val])
    refined_train_codes = set(refined_codes_list[n_val:])
    
    # --- General-only (exclui refined, pois refined já está separado) ---
    general_only = {pdb: info for pdb, info in general_filtered.items() 
                    if pdb not in refined_data}
    
    # --- Treino: refined restante + general-only ---
    train_codes = refined_train_codes | set(general_only.keys())
    
    # --- Labels: todos os pKa ---
    labels = {}
    for pdb in train_codes | val_codes:
        if pdb in refined_data:
            labels[pdb] = refined_data[pdb]['pka']
        elif pdb in general_data:
            labels[pdb] = general_data[pdb]['pka']
    
    for pdb in test_codes:
        if pdb in general_data:
            labels[pdb] = general_data[pdb]['pka']
        elif pdb in refined_data:
            labels[pdb] = refined_data[pdb]['pka']
    
    return train_codes, val_codes, test_codes, labels


# =============================================================================
# 3. PREPARAÇÃO DOS COMPLEXOS (converte ligante + combina)
# =============================================================================

def has_openbabel():
    return shutil.which("obabel") is not None


def prepare_single_complex(folder, pdb_code, use_obabel=True):
    """
    Prepara um único complexo: converte ligante → PDB, renomeia para LIG, combina.
    Retorna: (sucesso: bool, complex_path: str, erro: str)
    """
    files = os.listdir(folder)
    
    # Encontra proteína
    protein = next((f for f in files if f.endswith("_protein.pdb")), None)
    if not protein:
        return False, "", "Arquivo _protein.pdb não encontrado"
    
    # Encontra ligante
    ligand = next((f for f in files if f.endswith("_ligand.mol2")), None)
    if ligand is None:
        ligand = next((f for f in files if f.endswith("_ligand.sdf")), None)
    if not ligand:
        return False, "", "Arquivo _ligand.mol2/.sdf não encontrado"
    
    protein_path = os.path.join(folder, protein)
    ligand_path = os.path.join(folder, ligand)
    prefix = protein.replace("_protein.pdb", "")
    
    # Temporários
    lig_pdb_temp = os.path.join(folder, f"{prefix}_ligand_temp.pdb")
    lig_lig_temp = os.path.join(folder, f"{prefix}_ligand_LIG.pdb")
    complex_out = os.path.join(folder, f"{prefix}_complex.pdb")
    
    # Se o complexo já existe, pula
    if os.path.exists(complex_out) and os.path.getsize(complex_out) > 0:
        return True, complex_out, ""
    
    try:
        # Etapa 1: Converter ligante para PDB
        ok = False
        if use_obabel:
            result = subprocess.run(
                ["obabel", ligand_path, "-O", lig_pdb_temp],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60
            )
            ok = result.returncode == 0 and os.path.exists(lig_pdb_temp) and os.path.getsize(lig_pdb_temp) > 0
        
        if not ok:
            # Fallback: RDKit
            try:
                from rdkit import Chem, RDLogger
                RDLogger.DisableLog('rdApp.*')
                ext = os.path.splitext(ligand_path)[1].lower()
                mol = None
                if ext == ".mol2":
                    mol = Chem.MolFromMol2File(ligand_path, removeHs=False)
                elif ext == ".sdf":
                    suppl = Chem.SDMolSupplier(ligand_path, removeHs=False)
                    mol = next((m for m in suppl if m is not None), None)
                if mol is not None:
                    Chem.MolToPDBFile(mol, lig_pdb_temp)
                    ok = True
            except Exception:
                pass
        
        if not ok:
            _cleanup(lig_pdb_temp, lig_lig_temp)
            return False, "", "Falha na conversão do ligante"
        
        # Etapa 2: Renomear resíduo para LIG
        with open(lig_pdb_temp, "r") as infile, open(lig_lig_temp, "w") as outfile:
            for line in infile:
                if line.startswith(("ATOM", "HETATM")) and len(line) >= 20:
                    outfile.write(line[:17] + "LIG" + line[20:])
        
        if not os.path.exists(lig_lig_temp) or os.path.getsize(lig_lig_temp) == 0:
            _cleanup(lig_pdb_temp, lig_lig_temp)
            return False, "", "Falha ao renomear resíduo"
        
        # Etapa 3: Concatenar (cat | awk, igual ao original)
        with open(complex_out, "w") as outfile:
            for f in [protein_path, lig_lig_temp]:
                with open(f, "r") as infile:
                    for line in infile:
                        if line.startswith(("ATOM  ", "HETATM")):
                            outfile.write(line)
        
        _cleanup(lig_pdb_temp, lig_lig_temp)
        
        if os.path.exists(complex_out) and os.path.getsize(complex_out) > 0:
            return True, complex_out, ""
        else:
            return False, "", "Complexo gerado está vazio"
    
    except Exception as e:
        _cleanup(lig_pdb_temp, lig_lig_temp)
        return False, "", str(e)


def _cleanup(*files):
    for f in files:
        if f and os.path.exists(f):
            try:
                os.remove(f)
            except OSError:
                pass


# =============================================================================
# 4. PIPELINE PRINCIPAL
# =============================================================================

def run_pipeline(args):
    print("=" * 60)
    print("  PIPELINE OnionNet - Preparação de Complexos")
    print(f"  Modo: {args.mode.upper()}")
    print("=" * 60)
    
    # --- 1. Parse dos INDEX ---
    print("\n[1/6] Lendo INDEX files...")
    general_data = parse_index_data(args.index_general)
    refined_data = parse_index_data(args.index_refined)
    print(f"  General: {len(general_data)} complexos")
    print(f"  Refined: {len(refined_data)} complexos")
    
    # --- 2. CASF codes ---
    print("\n[2/6] Lendo códigos CASF-2016...")
    casf_codes = get_casf_codes(args.casf_dir)
    print(f"  CASF-2016: {len(casf_codes)} complexos")
    
    # --- 3. Filtrar e dividir ---
    print(f"\n[3/6] Filtrando (modo={args.mode}) e dividindo...")
    train_codes, val_codes, test_codes, labels = filter_and_split(
        general_data, refined_data, casf_codes,
        mode=args.mode, n_val=args.n_val, seed=args.seed
    )
    
    # Estatísticas de origem
    train_from_refined = sum(1 for c in train_codes if c in refined_data)
    train_from_general_only = len(train_codes) - train_from_refined
    
    print(f"  Treino:     {len(train_codes):>6} ({train_from_refined} refined + {train_from_general_only} general-only)")
    print(f"  Validação:  {len(val_codes):>6} (do refined)")
    print(f"  Teste:      {len(test_codes):>6} (CASF-2016)")
    
    # --- 4. Verificar quais existem em MERGE_DATA ---
    print(f"\n[4/6] Verificando pastas em {args.merge_data}...")
    available_dirs = set()
    if os.path.isdir(args.merge_data):
        available_dirs = {d.lower() for d in os.listdir(args.merge_data) 
                         if os.path.isdir(os.path.join(args.merge_data, d))}
    
    missing_train = train_codes - available_dirs
    missing_val = val_codes - available_dirs
    
    if missing_train:
        print(f"  AVISO: {len(missing_train)} complexos de treino não encontrados em MERGE_DATA")
    if missing_val:
        print(f"  AVISO: {len(missing_val)} complexos de validação não encontrados em MERGE_DATA")
    
    train_codes = train_codes & available_dirs
    val_codes = val_codes & available_dirs
    
    print(f"  Disponíveis - Treino: {len(train_codes)} | Validação: {len(val_codes)}")
    
    # --- 5. Preparar complexos ---
    print(f"\n[5/6] Preparando complexos PDB...")
    
    obabel_available = has_openbabel()
    if obabel_available:
        print("  Usando openbabel para conversão de ligantes")
    else:
        print("  AVISO: openbabel não encontrado, usando RDKit")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    results = {}  # pdb_code → complex_path
    errors = []
    
    all_codes_to_prepare = sorted(train_codes | val_codes)
    
    for pdb_code in tqdm(all_codes_to_prepare, desc="Preparando"):
        # Tenta encontrar a pasta (case-insensitive)
        folder = None
        for candidate in [pdb_code, pdb_code.upper(), pdb_code.lower()]:
            path = os.path.join(args.merge_data, candidate)
            if os.path.isdir(path):
                folder = path
                break
        
        if not folder:
            errors.append((pdb_code, "Pasta não encontrada"))
            continue
        
        ok, complex_path, err = prepare_single_complex(folder, pdb_code, obabel_available)
        if ok:
            results[pdb_code] = os.path.abspath(complex_path)
        else:
            errors.append((pdb_code, err))
    
    # Preparar CASF (test set) separadamente
    casf_results = {}
    for pdb_code in tqdm(sorted(test_codes), desc="Preparando CASF"):
        folder = None
        for candidate in [pdb_code, pdb_code.upper(), pdb_code.lower()]:
            path = os.path.join(args.casf_dir, candidate)
            if os.path.isdir(path):
                folder = path
                break
        
        if not folder:
            errors.append((pdb_code, "Pasta CASF não encontrada"))
            continue
        
        ok, complex_path, err = prepare_single_complex(folder, pdb_code, obabel_available)
        if ok:
            casf_results[pdb_code] = os.path.abspath(complex_path)
        else:
            errors.append((pdb_code, err))
    
    # --- 6. Salvar arquivos de saída ---
    print(f"\n[6/6] Salvando arquivos em {args.output_dir}...")
    
    suffix = f"_{args.mode}"
    
    # .dat files (caminhos para generate_features.py)
    def write_dat(filename, codes, results_dict):
        path = os.path.join(args.output_dir, filename)
        with open(path, 'w') as f:
            for pdb in sorted(codes):
                if pdb in results_dict:
                    f.write(results_dict[pdb] + "\n")
        return path
    
    train_dat = write_dat(f"complexes_train{suffix}.dat", train_codes, results)
    val_dat = write_dat(f"complexes_val{suffix}.dat", val_codes, results)
    test_dat = write_dat(f"complexes_test.dat", test_codes, casf_results)
    
    # Labels CSV (pdb_code, pKa, split)
    labels_path = os.path.join(args.output_dir, f"labels{suffix}.csv")
    with open(labels_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['pdb_code', 'pKa', 'split', 'source'])
        
        for pdb in sorted(train_codes):
            if pdb in labels and pdb in results:
                source = 'refined' if pdb in refined_data else 'general'
                writer.writerow([pdb, f"{labels[pdb]:.2f}", 'train', source])
        
        for pdb in sorted(val_codes):
            if pdb in labels and pdb in results:
                writer.writerow([pdb, f"{labels[pdb]:.2f}", 'validation', 'refined'])
        
        for pdb in sorted(test_codes):
            if pdb in labels and pdb in casf_results:
                writer.writerow([pdb, f"{labels[pdb]:.2f}", 'test', 'casf2016'])
    
    # Error log
    error_path = os.path.join(args.output_dir, f"errors{suffix}.log")
    with open(error_path, 'w') as f:
        for pdb, err in sorted(errors):
            f.write(f"{pdb}\t{err}\n")
    
    # --- Relatório final ---
    train_ok = sum(1 for c in train_codes if c in results)
    val_ok = sum(1 for c in val_codes if c in results)
    test_ok = len(casf_results)
    
    print(f"\n{'=' * 60}")
    print(f"  RELATÓRIO FINAL (modo: {args.mode})")
    print(f"{'=' * 60}")
    print(f"  Treino:     {train_ok:>6} complexos preparados")
    print(f"  Validação:  {val_ok:>6} complexos preparados")
    print(f"  Teste:      {test_ok:>6} complexos preparados (CASF-2016)")
    print(f"  Erros:      {len(errors):>6}")
    print(f"{'=' * 60}")
    print(f"  Arquivos gerados:")
    print(f"    {train_dat}")
    print(f"    {val_dat}")
    print(f"    {test_dat}")
    print(f"    {labels_path}")
    print(f"    {error_path}")
    print(f"{'=' * 60}")


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pipeline OnionNet: filtra, divide e prepara complexos PDBbind",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:

  # Versão estrita (remove IC50 + inexatos)
  python pipeline_onionnet.py \\
      --merge_data ./MERGE_DATA \\
      --casf_dir ./CASF-2016/coreset \\
      --index_general INDEX_general_PL_data.2020 \\
      --index_refined INDEX_refined_data.2020 \\
      --output_dir ./output_strict \\
      --mode strict

  # Versão relaxada (remove IC50, mantém inexatos Ki/Kd)
  python pipeline_onionnet.py \\
      --merge_data ./MERGE_DATA \\
      --casf_dir ./CASF-2016/coreset \\
      --index_general INDEX_general_PL_data.2020 \\
      --index_refined INDEX_refined_data.2020 \\
      --output_dir ./output_relaxed \\
      --mode relaxed

  # Rodar AMBAS as versões:
  for MODE in strict relaxed; do
      python pipeline_onionnet.py \\
          --merge_data ./MERGE_DATA \\
          --casf_dir ./CASF-2016/coreset \\
          --index_general INDEX_general_PL_data.2020 \\
          --index_refined INDEX_refined_data.2020 \\
          --output_dir ./output_$MODE \\
          --mode $MODE
  done
        """
    )
    
    parser.add_argument("--merge_data", type=str, required=True,
                        help="Pasta MERGE_DATA com todas as subpastas de complexos")
    parser.add_argument("--casf_dir", type=str, required=True,
                        help="Pasta do CASF-2016 (contendo subpastas com os 285 complexos)")
    parser.add_argument("--index_general", type=str, required=True,
                        help="Arquivo INDEX_general_PL_data.2020")
    parser.add_argument("--index_refined", type=str, required=True,
                        help="Arquivo INDEX_refined_data.2020")
    parser.add_argument("--output_dir", type=str, default="./onionnet_output",
                        help="Diretório de saída (default: ./onionnet_output)")
    parser.add_argument("--mode", type=str, choices=['strict', 'relaxed'], default='strict',
                        help="strict: remove IC50+inexatos | relaxed: remove só IC50")
    parser.add_argument("--n_val", type=int, default=1000,
                        help="Número de complexos do refined para validação (default: 1000)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed para reprodutibilidade do split (default: 42)")
    
    args = parser.parse_args()
    run_pipeline(args)
