#!/usr/bin/env python
"""
03_generate_channel3_hbond.py
-----------------------------
Gera Canal 3 (H-bonds esparso) no formato OnionNet.

Mesma lógica do Canal 2 (hidrofóbico):
  1. PLIP identifica QUAIS pares formam H-bonds (donoridx/acceptoridx no plipfixed)
  2. Índices mapeados para o PDB ORIGINAL via coordenadas 3D (tolerância 0.15 Å)
  3. Distâncias calculadas no PDB ORIGINAL com mdtraj (mesmos cutoffs do Canal 1)
  4. Resultado: ch3 ≤ ch1 por construção

Diferenças em relação ao Canal 2:
  - XML tags: hydrogen_bonds/hydrogen_bond (em vez de hydrophobic_interactions)
  - Átomos: donoridx/acceptoridx (em vez de protcarbonidx/ligcarbonidx)
  - O doador pode ser da proteína ou do ligante (campo protisdon)
    → precisa determinar qual é proteína e qual é ligante para
      montar o par na ordem correta (PROTEÍNA_LIGANTE)
  - Pares resultantes: N-O, O-N, O-O, N-N (diversidade maior que C-C)

Uso:
  python 03_generate_channel3_hbond.py \\
      -inp complexes.dat \\
      -plip_dir /caminho/plip_results \\
      -out channel3_hbond_features.csv \\
      -lig LIG
"""

import os
import sys
import glob
import itertools
import argparse
import logging
import warnings

import numpy as np
import pandas as pd
import mdtraj as mt
from xml.etree import ElementTree as ET
from collections import OrderedDict
from tqdm import tqdm

# ─── Constantes (idênticas ao Canal 1 e Canal 2) ─────────────────────────────

ALL_ELEMENTS = ["H", "C", "O", "N", "P", "S", "HAX", "DU"]
KEYS = ["_".join(x) for x in itertools.product(ALL_ELEMENTS, ALL_ELEMENTS)]

N_SHELLS  = 60
N_CUTOFFS = np.linspace(0.1, 3.1, N_SHELLS)  # mesmos cutoffs do Canal 1

# ─── Utilitários (idênticos ao Canal 2) ───────────────────────────────────────

def get_elementtype(e: str) -> str:
    if e in ALL_ELEMENTS:
        return e
    elif e in ("Cl", "Br", "I", "F"):
        return "HAX"
    return "DU"


def dist_to_shell(dist_nm: float) -> int:
    """
    Retorna o índice do shell (0-based) para uma distância em nm.
    Mesma lógica do Canal 1 e Canal 2.
    """
    if dist_nm > N_CUTOFFS[-1]:
        return -1
    for i, cutoff in enumerate(N_CUTOFFS):
        if dist_nm <= cutoff:
            return i
    return -1


def extract_complex_id(path: str) -> str:
    parts = path.split("/")
    if len(parts) >= 2:
        cid = parts[-2]
        if len(cid) == 4 and cid[0].isdigit():
            return cid
    return os.path.basename(path).split("_")[0].split(".")[0]


def find_plipfixed_pdb(plip_dir: str, cid: str) -> str:
    subdir = os.path.join(plip_dir, cid)
    matches = glob.glob(os.path.join(subdir, "plipfixed.*.pdb"))
    if not matches:
        matches = glob.glob(os.path.join(subdir, "plipfixed_*.pdb"))
    if not matches:
        raise FileNotFoundError(f"Nenhum plipfixed*.pdb em: {subdir}")
    return matches[0]


def find_report_xml(plip_dir: str, cid: str) -> str:
    subdir = os.path.join(plip_dir, cid)
    if not os.path.isdir(subdir):
        raise FileNotFoundError(f"Pasta PLIP não encontrada: {subdir}")
    for candidate in [f"{cid}_complex_report.xml", "report.xml"]:
        path = os.path.join(subdir, candidate)
        if os.path.exists(path):
            return path
    matches = glob.glob(os.path.join(subdir, "*report.xml"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Nenhum *report.xml em: {subdir}")


# ─── Mapeamento plipfixed → PDB original (idêntico ao Canal 2) ───────────────

def build_serial_to_coord_map(plipfixed_path: str, serials: set):
    traj = mt.load_pdb(plipfixed_path)
    table, _ = traj.topology.to_dataframe()
    xyz = traj.xyz[0]
    result = {}
    for serial in serials:
        rows = table[table["serial"] == serial]
        if rows.empty:
            continue
        idx = rows.index[0]
        result[serial] = xyz[idx]
    return result


def map_coords_to_original(orig_xyz, plip_serial_coords, tolerance_nm=0.015):
    mapping = {}
    for serial, coord in plip_serial_coords.items():
        dists = np.linalg.norm(orig_xyz - coord, axis=1)
        nearest = int(np.argmin(dists))
        if dists[nearest] <= tolerance_nm:
            mapping[serial] = nearest
    return mapping


# ─── Parsing do XML PLIP — H-bonds ───────────────────────────────────────────

def parse_hbond_pairs(xml_path: str, lig_code: str):
    """
    Extrai pares de H-bond do report.xml.

    Retorna lista de tuplas (prot_serial, lig_serial) onde:
      - prot_serial = índice (1-based no plipfixed) do átomo da PROTEÍNA
      - lig_serial  = índice (1-based no plipfixed) do átomo do LIGANTE

    O campo protisdon determina quem é quem:
      - protisdon=True  → donoridx é proteína, acceptoridx é ligante
      - protisdon=False → donoridx é ligante, acceptoridx é proteína
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    pairs = []

    for bs in root.findall("bindingsite"):
        hetid = bs.findtext("identifiers/hetid", default="").strip()
        if hetid.upper() != lig_code.upper():
            continue

        for elem in bs.findall(
            "interactions/hydrogen_bonds/hydrogen_bond"
        ):
            donor_s   = elem.findtext("donoridx")
            acceptor_s = elem.findtext("acceptoridx")
            protisdon  = elem.findtext("protisdon", default="").strip()

            if not donor_s or not acceptor_s:
                continue

            donor_idx   = int(donor_s)
            acceptor_idx = int(acceptor_s)

            # Determina qual é proteína e qual é ligante
            if protisdon.lower() == "true":
                # Proteína é o doador, ligante é o aceitador
                prot_serial = donor_idx
                lig_serial  = acceptor_idx
            else:
                # Ligante é o doador, proteína é o aceitador
                prot_serial = acceptor_idx
                lig_serial  = donor_idx

            pairs.append((prot_serial, lig_serial))

    return pairs


# ─── Geração de features do Canal 3 ──────────────────────────────────────────

def generate_channel3_features(original_pdb_path, plip_dir, lig_code):
    """
    Gera 3840 features (Canal 3 H-bond esparso) para um complexo.

    Lógica idêntica ao Canal 2, exceto:
      - Extrai pares de H-bond (em vez de hidrofóbicos)
      - Usa donoridx/acceptoridx (em vez de protcarbonidx/ligcarbonidx)
      - Determina ordem proteína/ligante via protisdon
    """
    cid = extract_complex_id(original_pdb_path)
    xml_path = find_report_xml(plip_dir, cid)

    # 1. Parse pares de H-bond do PLIP (seriais do plipfixed.pdb)
    plip_pairs = parse_hbond_pairs(xml_path, lig_code)

    empty = [0.0] * (N_SHELLS * len(KEYS))
    if not plip_pairs:
        return empty

    # 2. Carrega PDB ORIGINAL (mesmo arquivo usado pelo Canal 1)
    traj = mt.load_pdb(original_pdb_path)
    top  = traj.topology
    table, _ = top.to_dataframe()
    orig_xyz = traj.xyz[0]

    # 3. Mapeia seriais do plipfixed → índices mdtraj do PDB original
    all_serials = set()
    for ps, ls in plip_pairs:
        all_serials.add(ps)
        all_serials.add(ls)

    plipfixed_path = find_plipfixed_pdb(plip_dir, cid)
    plip_coords = build_serial_to_coord_map(plipfixed_path, all_serials)
    serial_to_orig = map_coords_to_original(orig_xyz, plip_coords)

    # Converte pares para índices do PDB original
    # Mantém a ordem (proteína, ligante) definida por protisdon
    valid_pairs = []
    for ps, ls in plip_pairs:
        orig_p = serial_to_orig.get(ps)
        orig_l = serial_to_orig.get(ls)
        if orig_p is not None and orig_l is not None:
            valid_pairs.append((orig_p, orig_l))

    if not valid_pairs:
        return empty

    # 4. Calcula distâncias no PDB ORIGINAL (mesmo método do Canal 1)
    dists_nm = mt.compute_distances(traj, atom_pairs=valid_pairs)[0]

    # 5. Obtém elementos do PDB original
    elements_by_idx = {}
    for idx in range(len(table)):
        elements_by_idx[idx] = get_elementtype(str(table["element"].iloc[idx]))

    # 6. Bina nos shells (mesma lógica exata do Canal 1 e Canal 2)
    shell_counts = [OrderedDict.fromkeys(KEYS, 0.0) for _ in range(N_SHELLS)]

    for (pi, li), dist in zip(valid_pairs, dists_nm):
        shell_id = dist_to_shell(float(dist))
        if shell_id < 0:
            continue

        # pi = átomo da proteína, li = átomo do ligante (ordem já definida)
        prot_elem = elements_by_idx.get(pi, "DU")
        lig_elem  = elements_by_idx.get(li, "DU")
        key = f"{prot_elem}_{lig_elem}"

        if key in shell_counts[shell_id]:
            shell_counts[shell_id][key] += 1.0

    result = []
    for shell in shell_counts:
        result.extend(shell.values())
    return result


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(
        filename="warnings_ch3.log", filemode="w",
        level=logging.WARNING, format="%(asctime)s - %(message)s",
    )
    logging.captureWarnings(True)
    warnings.filterwarnings("ignore")

    parser = argparse.ArgumentParser(
        description="Gera Canal 3 (H-bond esparso) no formato OnionNet.\n"
                    "Usa o PDB original para distâncias, garantindo ch3 ≤ ch1."
    )
    parser.add_argument("-inp", required=True,
                        help="Arquivo complexes.dat (caminhos dos PDBs originais)")
    parser.add_argument("-plip_dir", required=True,
                        help="Diretório raiz dos resultados PLIP")
    parser.add_argument("-out", default="channel3_hbond_features.csv",
                        help="CSV de saída")
    parser.add_argument("-lig", default="LIG",
                        help="Resname do ligante (padrão: LIG)")
    args = parser.parse_args()

    with open(args.inp) as f:
        lines = [x.strip() for x in f if x.strip() and not x.startswith("#")]

    # Nomes de colunas com prefixo ch3_
    col_names = []
    for shell in range(N_SHELLS):
        for k in KEYS:
            col_names.append(f"ch3_{k}_{shell}")

    all_results      = []
    successful_paths = []
    error_log        = []

    print(f"Gerando Canal 3 (H-bond esparso) — {len(lines)} complexos")
    print(f"PLIP dir: {args.plip_dir}")
    print(f"Usando PDB ORIGINAL para distâncias (consistente com Canal 1 e Canal 2)\n")

    for pdb_path in tqdm(lines, desc="Canal 3 (H-bond)"):
        try:
            feats = generate_channel3_features(
                pdb_path, args.plip_dir, args.lig
            )
            all_results.append(feats)
            successful_paths.append(pdb_path)
        except Exception as e:
            error_log.append(f"{pdb_path} | {e}")
            print(f"\nErro: {pdb_path}: {e}")

    if all_results:
        df = pd.DataFrame(all_results, columns=col_names)
        df.index = [extract_complex_id(p) for p in successful_paths]
        df.index.name = "complex_id"
        df.to_csv(args.out, sep=",", float_format="%.1f", index=True)

        nz = int((df != 0).sum().sum())
        total_cells = df.size

        # Análise dos pares encontrados
        pair_counts = {}
        for col in df.columns:
            if df[col].sum() > 0:
                pair = col.replace("ch3_", "").rsplit("_", 1)[0]
                pair_counts[pair] = pair_counts.get(pair, 0) + df[col].sum()

        print(f"\n✓ Salvo: {args.out}")
        print(f"  Shape: {df.shape}")
        print(f"  Valores não-zero: {nz}")
        print(f"  Sparsidade: {(1 - nz / total_cells) * 100:.2f}%")
        print(f"\n  Pares atômicos encontrados:")
        for pair, count in sorted(pair_counts.items(), key=lambda x: -x[1]):
            print(f"    {pair}: {count:.0f} contatos")

    with open("errored_ch3.log", "w") as f:
        for msg in error_log:
            f.write(msg + "\n")

    print(f"\nFinalizado: {len(successful_paths)}/{len(lines)} complexos.")
    if error_log:
        print(f"Erros salvos em: errored_ch3.log")


if __name__ == "__main__":
    main()
