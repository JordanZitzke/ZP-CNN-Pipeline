#!/usr/bin/env python

import numpy as np
import pandas as pd
import mdtraj as mt
import math
import itertools
import sys
from collections import OrderedDict
import argparse
from argparse import RawDescriptionHelpFormatter
from tqdm import tqdm
import os
import logging  # 🔹 NOVO: Importa o módulo de logging
import warnings # 🔹 NOVO: Importa o módulo de avisos

ALL_ELEMENTS = ["H", "C", "O", "N", "P", "S", "HAX", "DU"]

class AtomTypeCounts(object):
    def __init__(self, pdb_fn, lig_code):
        try:
            # 🔹 NOTA: Os avisos gerados por esta linha serão capturados
            self.pdb = mt.load_pdb(pdb_fn) 
        except Exception as e:
            print(f"Erro ao carregar PDB {pdb_fn}: {e}")
            raise
            
        self.receptor_indices = np.array([])
        self.ligand_indices = np.array([])
        self.rec_ele = np.array([])
        self.lig_ele = np.array([])
        self.lig_code = lig_code
        self.pdb_parsed_ = False
        self.distance_computed_ = False
        self.distance_matrix_ = np.array([])
        self.counts_ = np.array([])

    def parsePDB(self, rec_sele="protein", lig_sele="UNK"):
        top = self.pdb.topology
        self.receptor_indices = top.select(rec_sele)
        self.ligand_indices = top.select("resname " + lig_sele)
        
        if len(self.ligand_indices) == 0:
            raise ValueError(f"Nenhum átomo encontrado para o ligante com resname '{lig_sele}'")
            
        table, bond = top.to_dataframe()
        self.rec_ele = table['element'][self.receptor_indices]
        self.lig_ele = table['element'][self.ligand_indices]
        self.pdb_parsed_ = True
        return self

    def distance_pairs(self):
        if not self.pdb_parsed_:
            self.parsePDB(lig_sele=self.lig_code)
            
        all_pairs = list(itertools.product(self.receptor_indices, self.ligand_indices))
        if not all_pairs:
            raise ValueError("Não foi possível gerar pares de distância (receptor ou ligante vazio?)")
            
        self.distance_matrix_ = mt.compute_distances(self.pdb, atom_pairs=all_pairs)[0]
        self.distance_computed_ = True
        return self

    def switchFuction(self, x, d0=7.0, m=12, n=6):
        count = 0.0
        try:
            count = (1.0 - math.pow((x / d0), n)) / (1.0 - math.pow((x / d0), m))
        except ZeroDivisionError:
            print("Divide by zero, ", x, d0)
        return count

    def cutoff_count(self, cutoff=0.35, switch=False):
        if switch:
            vect_switch = np.vectorize(self.switchFuction)
            self.distance_matrix_ = vect_switch(self.distance_matrix_)
        self.counts_ = (self.distance_matrix_ <= cutoff) * 1.0
        return self

def get_elementtype(e):
    if e in ALL_ELEMENTS:
        return e
    elif e in ['Cl', 'Br', 'I', 'F']:
        return 'HAX'
    else:
        return "DU"

def generate_features(complex_fn, lig_code, ncutoffs):
    keys = ["_".join(x) for x in list(itertools.product(ALL_ELEMENTS, ALL_ELEMENTS))]
    
    cplx = AtomTypeCounts(complex_fn, lig_code)
    cplx.parsePDB(rec_sele="protein", lig_sele=lig_code)
    
    new_lig = list(map(get_elementtype, cplx.lig_ele))
    new_rec = list(map(get_elementtype, cplx.rec_ele))
    
    rec_lig_element_combines = ["_".join(x) for x in list(itertools.product(new_rec, new_lig))]
    
    cplx.distance_pairs()
    
    counts = []
    onion_counts = []
    
    for i, cutoff in enumerate(ncutoffs):
        cplx.cutoff_count(cutoff)
        if i == 0:
            onion_counts.append(cplx.counts_)
        else:
            onion_counts.append(cplx.counts_ - counts[-1])
        counts.append(cplx.counts_)
        
    results = []
    
    for n in range(len(ncutoffs)):
        d = OrderedDict.fromkeys(keys, 0.0) 
        for e_e, c in zip(rec_lig_element_combines, onion_counts[n]):
            if e_e in d:
                d[e_e] += c
        results.extend(list(d.values()))
        
    return results, keys

if __name__ == "__main__":

    # 🔹 NOVO BLOCO: Configuração do Log de Avisos 🔹
    # Configura o 'logging' para escrever em um arquivo
    logging.basicConfig(
        filename='warnings.log', # Nome do arquivo de log
        filemode='w',            # 'w' para sobrescrever o arquivo a cada execução
        level=logging.WARNING,   # Nível de log (captura warnings e acima)
        format='%(asctime)s - %(message)s' # Formato da mensagem
    )
    
    # Redireciona todos os avisos (warnings) do Python para o sistema de 'logging'
    logging.captureWarnings(True)
    # 🔹 FIM DO NOVO BLOCO 🔹

    parser = argparse.ArgumentParser(formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("-inp", type=str, required=True, help="Arquivo input.dat contendo os caminhos dos complexos PDB")
    parser.add_argument("-out", type=str, default="output_features.csv", help="Arquivo de saída CSV")
    parser.add_argument("-lig", type=str, default="LIG", help="Nome do resíduo do ligante (padrão = LIG)")
    args = parser.parse_args()

    with open(args.inp) as f:
        lines = [x.strip() for x in f if x.strip() and not x.startswith("#")]

    total = len(lines)
    n_shells = 60
    n_cutoffs = np.linspace(0.1, 3.1, n_shells)
    all_results = []
    successful_paths = []
    error_log = []
    
    base_keys = ["_".join(x) for x in list(itertools.product(ALL_ELEMENTS, ALL_ELEMENTS))]

    print("Gerando features...")
    
    # A barra tqdm agora deve ficar limpa
    for pdb_path in tqdm(lines, desc="Processando complexos"):
        try:
            r, _ = generate_features(pdb_path, args.lig, n_cutoffs)
            all_results.append(r)
            successful_paths.append(pdb_path)
        except Exception as e:
            error_log.append(pdb_path)
            # Erros de execução (Exceções) ainda serão impressos, o que é bom
            print(f"\nErro no complexo {pdb_path}: {str(e)}") 

    if all_results:
        df = pd.DataFrame(all_results)
        
        col_n = []
        for i in range(len(n_cutoffs)):
            for n in base_keys:
                col_n.append(n + "_" + str(i))
        
        if len(col_n) == df.shape[1]:
            df.columns = col_n
        else:
            print(f"Erro: Número de colunas esperado ({len(col_n)}) não bate com o gerado ({df.shape[1]})")

        def extract_complex_id(path):
            parts = path.split('/')
            if len(parts) >= 2:
                complex_id = parts[-2]
                if len(complex_id) == 4 and complex_id[0].isdigit():
                     return complex_id
            
            filename = os.path.basename(path)
            return filename.split('_')[0].split('.')[0]

        df.index = [extract_complex_id(path) for path in successful_paths]
        df.index.name = "complex_id"
        
        df.to_csv(args.out, sep=",", float_format="%.1f", index=True)

    with open("errored_complexes.log", "w") as f:
        for p in error_log:
            f.write(p + "\n")

    print(f"Finalizado: {len(successful_paths)}/{total} complexos processados com sucesso.")
    
    # 🔹 NOVO BLOCO: Mensagem final informando sobre o log 🔹
    print(f"Log de erros (complexos que falharam) salvo em: errored_complexes.log")
    print(f"Log de avisos (warnings do mdtraj) salvo em: warnings.log")
    # 🔹 FIM DO NOVO BLOCO 🔹