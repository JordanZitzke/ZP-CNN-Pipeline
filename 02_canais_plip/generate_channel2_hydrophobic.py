#!/usr/bin/env python
"""
02_generate_channel2.py (v2 — corrigido)
------------------------------------------
Gera Canal 2 (hidrofóbico) garantindo ch2 ≤ ch1 por construção.

Causa-raiz do bug anterior:
  O Canal 1 calcula distâncias a partir do PDB original (complexes.dat),
  enquanto a versão anterior do Canal 2 usava o plipfixed.pdb do PLIP.
  Coordenadas ligeiramente diferentes → mesmo par cai em shells diferentes
  → violações ch2 > ch1.

Correção:
  1. PLIP é usado APENAS para identificar QUAIS pares são hidrofóbicos
     (extrai serial indices do plipfixed.pdb).
  2. Esses seriais são mapeados para átomos do PDB ORIGINAL via
     correspondência de coordenadas 3D (vizinho mais próximo, tolerância 0.15 Å).
  3. As distâncias são calculadas no PDB ORIGINAL com mdtraj,
     usando os MESMOS cutoffs do Canal 1: np.linspace(0.1, 3.1, 60).
  4. Resultado: ch2 é um subconjunto exato de ch1 → ch2 ≤ ch1 sempre.

Uso:
  python 02_generate_channel2.py \\
      -inp complexes.dat \\
      -plip_dir /caminho/plip_results \\
      -out channel2_features.csv \\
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

# ─── Constantes (idênticas ao Canal 1) ────────────────────────────────────────

ALL_ELEMENTS = ["H", "C", "O", "N", "P", "S", "HAX", "DU"]
KEYS = ["_".join(x) for x in itertools.product(ALL_ELEMENTS, ALL_ELEMENTS)]

N_SHELLS  = 60
# IMPORTANTE: mesmos cutoffs do Canal 1 (generate_features.py)
N_CUTOFFS = np.linspace(0.1, 3.1, N_SHELLS)

# ─── Utilitários ──────────────────────────────────────────────────────────────

def get_elementtype(e: str) -> str:
    if e in ALL_ELEMENTS:
        return e
    elif e in ("Cl", "Br", "I", "F"):
        return "HAX"
    return "DU"


def dist_to_shell(dist_nm: float) -> int:
    """
    Retorna o índice do shell (0-based) para uma distância em nm.
    Usa os mesmos cutoffs do Canal 1: np.linspace(0.1, 3.1, 60).

    Shell 0:  dist <= cutoff[0]
    Shell n:  cutoff[n-1] < dist <= cutoff[n]
    Fora:     dist > cutoff[59] → retorna -1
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


# ─── Parsing do XML PLIP ─────────────────────────────────────────────────────

def parse_hydrophobic_pairs(xml_path: str, lig_code: str):
    """
    Extrai pares (prot_serial, lig_serial) hidrofóbicos do report.xml.
    Os seriais são 1-based do plipfixed.pdb.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    pairs = []
    for bs in root.findall("bindingsite"):
        hetid = bs.findtext("identifiers/hetid", default="").strip()
        if hetid.upper() != lig_code.upper():
            continue
        for elem in bs.findall(
            "interactions/hydrophobic_interactions/hydrophobic_interaction"
        ):
            prot_s = elem.findtext("protcarbonidx")
            lig_s  = elem.findtext("ligcarbonidx")
            if prot_s and lig_s:
                pairs.append((int(prot_s), int(lig_s)))
    return pairs


# ─── Mapeamento plipfixed → PDB original ─────────────────────────────────────

def build_serial_to_coord_map(plipfixed_path: str, serials: set):
    """
    Carrega o plipfixed.pdb e retorna {serial_1based: coord_xyz_nm}
    apenas para os seriais solicitados.
    """
    traj = mt.load_pdb(plipfixed_path)
    table, _ = traj.topology.to_dataframe()
    xyz = traj.xyz[0]  # (n_atoms, 3) em nm

    result = {}
    for serial in serials:
        rows = table[table["serial"] == serial]
        if rows.empty:
            continue
        idx = rows.index[0]
        result[serial] = xyz[idx]
    return result


def map_coords_to_original(orig_xyz, plip_serial_coords, tolerance_nm=0.015):
    """
    Para cada serial do plipfixed, encontra o átomo mais próximo no PDB original.

    Args:
        orig_xyz: array (n_atoms, 3) do PDB original em nm
        plip_serial_coords: dict {serial: coord_xyz_nm}
        tolerance_nm: distância máxima para aceitar a correspondência (0.015 nm = 0.15 Å)

    Returns:
        dict {plip_serial: mdtraj_idx_no_original}
    """
    mapping = {}
    for serial, coord in plip_serial_coords.items():
        dists = np.linalg.norm(orig_xyz - coord, axis=1)
        nearest = int(np.argmin(dists))
        if dists[nearest] <= tolerance_nm:
            mapping[serial] = nearest
        # Se a distância for > tolerância, o átomo pode ter sido adicionado/removido
        # pelo PLIP — ignoramos esse par silenciosamente.
    return mapping


# ─── Geração de features do Canal 2 ──────────────────────────────────────────

def find_report_xml(plip_dir: str, cid: str) -> str:
    """
    Localiza o XML de report do PLIP na subpasta do complexo.
    Aceita: report.xml, {cid}_complex_report.xml, *report.xml
    """
    subdir = os.path.join(plip_dir, cid)
    if not os.path.isdir(subdir):
        raise FileNotFoundError(f"Pasta PLIP não encontrada: {subdir}")

    # Tenta nomes conhecidos primeiro (mais rápido que glob)
    for candidate in [
        f"{cid}_complex_report.xml",
        "report.xml",
    ]:
        path = os.path.join(subdir, candidate)
        if os.path.exists(path):
            return path

    # Fallback: qualquer *report.xml
    matches = glob.glob(os.path.join(subdir, "*report.xml"))
    if matches:
        return matches[0]

    raise FileNotFoundError(
        f"Nenhum *report.xml em: {subdir} "
        f"(conteúdo: {os.listdir(subdir)})"
    )


def generate_channel2_features(original_pdb_path, plip_dir, lig_code, xml_name=None):
    """
    Gera 3840 features (Canal 2 hidrofóbico) para um complexo.

    Usa o PDB ORIGINAL para calcular distâncias (mesmo que o Canal 1).
    O PLIP serve apenas para identificar quais pares são hidrofóbicos.
    """
    cid = extract_complex_id(original_pdb_path)
    xml_path = find_report_xml(plip_dir, cid)

    # 1. Parse pares hidrofóbicos do PLIP (seriais do plipfixed.pdb)
    plip_pairs = parse_hydrophobic_pairs(xml_path, lig_code)

    # Resultado vazio se não há interações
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

    # 6. Bina nos shells (mesma lógica exata do Canal 1)
    shell_counts = [OrderedDict.fromkeys(KEYS, 0.0) for _ in range(N_SHELLS)]

    for (pi, li), dist in zip(valid_pairs, dists_nm):
        shell_id = dist_to_shell(float(dist))
        if shell_id < 0:
            continue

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
        filename="warnings_ch2.log", filemode="w",
        level=logging.WARNING, format="%(asctime)s - %(message)s",
    )
    logging.captureWarnings(True)
    warnings.filterwarnings("ignore")

    parser = argparse.ArgumentParser(
        description="Gera Canal 2 (hidrofóbico) no formato OnionNet.\n"
                    "Usa o PDB original para distâncias, garantindo ch2 ≤ ch1."
    )
    parser.add_argument("-inp", required=True,
                        help="Arquivo complexes.dat (caminhos dos PDBs originais)")
    parser.add_argument("-plip_dir", required=True,
                        help="Diretório raiz dos resultados PLIP")
    parser.add_argument("-out", default="channel2_features.csv",
                        help="CSV de saída")
    parser.add_argument("-lig", default="LIG",
                        help="Resname do ligante (padrão: LIG)")
    parser.add_argument("-xml_name", default="report.xml",
                        help="Nome do XML em cada subpasta PLIP")
    args = parser.parse_args()

    with open(args.inp) as f:
        lines = [x.strip() for x in f if x.strip() and not x.startswith("#")]

    # Nomes de colunas com prefixo ch2_
    col_names = []
    for shell in range(N_SHELLS):
        for k in KEYS:
            col_names.append(f"ch2_{k}_{shell}")

    all_results      = []
    successful_paths = []
    error_log        = []

    print(f"Gerando Canal 2 (hidrofóbico) — {len(lines)} complexos")
    print(f"PLIP dir: {args.plip_dir}")
    print(f"Usando PDB ORIGINAL para distâncias (consistente com Canal 1)\n")

    for pdb_path in tqdm(lines, desc="Canal 2"):
        try:
            feats = generate_channel2_features(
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
        print(f"\n✓ Salvo: {args.out}")
        print(f"  Shape: {df.shape}")
        print(f"  Valores não-zero: {nz}")
        print(f"  Sparsidade: {(1 - nz / df.size) * 100:.2f}%")

    with open("errored_ch2.log", "w") as f:
        for msg in error_log:
            f.write(msg + "\n")

    print(f"\nFinalizado: {len(successful_paths)}/{len(lines)} complexos.")
    if error_log:
        print(f"Erros salvos em: errored_ch2.log")


if __name__ == "__main__":
    main()
