#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script para preparar complexos proteína-ligante compatíveis com OnionNet.

Autor: Jordan + ChatGPT
Data: 2025-10-27

Funcionalidades:
    - Percorre todas as subpastas do conjunto refinado (refined-set)
    - Encontra arquivos *_protein.pdb e *_ligand.(mol2|sdf)
    - Converte o ligante para PDB via RDKit
    - Renomeia o resíduo para 'LIG'
    - Concatena proteína + ligante (mantendo ATOM e HETATM)
    - Gera complexos *_complex.pdb
    - Cria um arquivo complexes.dat e complexes_error.log na pasta raiz do refined-set
    - Mostra apenas uma barra de progresso fixa
"""

import os
import sys
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger
from tqdm import tqdm

# 🔇 Desativa logs e avisos do RDKit (mantém o terminal limpo)
RDLogger.DisableLog('rdApp.*')


def convert_ligand_to_pdb(ligand_file, output_pdb):
    """Converte ligante .mol2 ou .sdf em .pdb usando RDKit."""
    ext = os.path.splitext(ligand_file)[1].lower()
    mol = None
    try:
        if ext == ".mol2":
            mol = Chem.MolFromMol2File(ligand_file, removeHs=False)
        elif ext == ".sdf":
            suppl = Chem.SDMolSupplier(ligand_file, removeHs=False)
            mol = next((m for m in suppl if m is not None), None)
    except Exception:
        return False

    if mol is None:
        return False

    try:
        Chem.MolToPDBFile(mol, output_pdb)
        return True
    except Exception:
        return False


def rename_residue_to_LIG(pdb_in, pdb_out):
    """Renomeia o resíduo do ligante para 'LIG'."""
    try:
        with open(pdb_in, "r") as infile, open(pdb_out, "w") as outfile:
            for line in infile:
                if line.startswith(("ATOM", "HETATM")):
                    new_line = line[:17] + "LIG" + line[20:]
                    outfile.write(new_line)
        return True
    except Exception:
        return False


def combine_protein_ligand(protein_pdb, ligand_pdb, output_pdb):
    """Combina proteína e ligante em um único arquivo PDB."""
    try:
        with open(output_pdb, "w") as outfile:
            for f in [protein_pdb, ligand_pdb]:
                with open(f, "r") as infile:
                    for line in infile:
                        if line.startswith(("ATOM", "HETATM")):
                            outfile.write(line)
        return True
    except Exception:
        return False


def prepare_complexes(refined_set_path):
    """Percorre todas as subpastas do refined-set e prepara complexos."""
    if not os.path.isdir(refined_set_path):
        print(f"Caminho inválido: {refined_set_path}")
        sys.exit(1)

    output_dat = os.path.join(refined_set_path, "complexes.dat")
    error_log = os.path.join(refined_set_path, "complexes_error.log")

    all_dirs = [
        d for d in os.listdir(refined_set_path)
        if os.path.isdir(os.path.join(refined_set_path, d))
    ]

    total_processed = 0
    total_errors = 0

    with open(output_dat, "w") as dat_file, open(error_log, "w") as log_file:
        with tqdm(total=len(all_dirs), desc="Processando complexos", unit="complexo", dynamic_ncols=True) as pbar:
            for d in all_dirs:
                folder = os.path.join(refined_set_path, d)
                files_in_folder = os.listdir(folder)

                protein = next((f for f in files_in_folder if f.endswith("_protein.pdb")), None)
                ligand = next((f for f in files_in_folder if f.endswith("_ligand.mol2")), None)
                if ligand is None:
                    ligand = next((f for f in files_in_folder if f.endswith("_ligand.sdf")), None)

                success = True

                if not protein or not ligand:
                    log_file.write(f"{d}: Arquivos protein/ligand não encontrados.\n")
                    total_errors += 1
                    success = False
                else:
                    protein_path = os.path.join(folder, protein)
                    ligand_path = os.path.join(folder, ligand)

                    prefix = protein.split("_protein.pdb")[0]
                    ligand_pdb = os.path.join(folder, f"{prefix}_ligand_temp.pdb")
                    ligand_renamed = os.path.join(folder, f"{prefix}_ligand_LIG.pdb")
                    complex_out = os.path.join(folder, f"{prefix}_complex.pdb")

                    # Etapas do pipeline
                    if not convert_ligand_to_pdb(ligand_path, ligand_pdb):
                        log_file.write(f"{d}: Falha ao converter ligante.\n")
                        total_errors += 1
                        success = False
                    else:
                        if not rename_residue_to_LIG(ligand_pdb, ligand_renamed):
                            log_file.write(f"{d}: Falha ao renomear ligante.\n")
                            total_errors += 1
                            success = False
                        elif not combine_protein_ligand(protein_path, ligand_renamed, complex_out):
                            log_file.write(f"{d}: Falha ao combinar proteína e ligante.\n")
                            total_errors += 1
                            success = False
                        elif not os.path.exists(complex_out):
                            log_file.write(f"{d}: Complexo não gerado.\n")
                            total_errors += 1
                            success = False

                    # Limpeza
                    for tmp in [ligand_pdb, ligand_renamed]:
                        if os.path.exists(tmp):
                            os.remove(tmp)

                if success:
                    dat_file.write(os.path.abspath(os.path.join(folder, f"{prefix}_complex.pdb")) + "\n")
                    total_processed += 1

                pbar.update(1)

    print(f"\nComplexos processados: {total_processed}")
    print(f"Complexos com erro: {total_errors}")
    print("Arquivos gerados: complexes.dat e complexes_error.log")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Uso: python prepare_complexes_onionnet.py /caminho/para/refined-set")
        sys.exit(1)

    refined_set_path = sys.argv[1]
    prepare_complexes(refined_set_path)
