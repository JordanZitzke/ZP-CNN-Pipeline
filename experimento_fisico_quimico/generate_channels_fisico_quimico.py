#!/usr/bin/env python
"""
generate_physicochemical_channels.py
-------------------------------------
Gera canais de eletronegatividade (EN) e polarizabilidade (POL)
a partir do Canal 1 (geométrico) do OnionNet.

Canal EN:  N_EN  = N × |χ_A − χ_B|   (diferença de eletronegatividade de Pauling)
Canal POL: N_POL = N × (α_A × α_B)   (produto das polarizabilidades atômicas)

Onde N é a contagem original do Canal 1 para o par A-B na casca k.

Entrada:
  CSVs do modelo de 1 canal (ch1_* + pKa), já divididos em train/val/test.
  OU CSVs com colunas ch1_* de qualquer modelo existente.

Saída:
  CSVs de 3 canais (ch1_* + chEN_* + chPOL_* + pKa) prontos para treinamento.

Uso:
  python generate_physicochemical_channels.py \\
      -train train_1ch.csv \\
      -val val_1ch.csv \\
      -test test_1ch.csv \\
      -outdir data_3ch_physchem/

Referência:
  Valores de eletronegatividade: escala de Pauling
  Valores de polarizabilidade: CRC Handbook of Chemistry and Physics

  Tipo   χ       α (ų)
  H      2.20    0.667
  C      2.55    1.76
  N      3.04    1.10
  O      3.44    0.802
  P      2.19    3.63
  S      2.58    2.90
  HAX    3.19    2.79   (média de F, Cl, Br, I)
  DU     0.00    0.00   (elementos raros — zera contribuição)
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np

# ============================================================================
# PROPRIEDADES TABELADAS
# ============================================================================

# Eletronegatividade de Pauling
CHI = {
    "H":   2.20,
    "C":   2.55,
    "N":   3.04,
    "O":   3.44,
    "P":   2.19,
    "S":   2.58,
    "HAX": 3.19,  # média simples de F(3.98), Cl(3.16), Br(2.96), I(2.66)
    "DU":  0.00,
}

# Polarizabilidade atômica (ų)
ALPHA_POL = {
    "H":   0.667,
    "C":   1.76,
    "N":   1.10,
    "O":   0.802,
    "P":   3.63,
    "S":   2.90,
    "HAX": 2.79,  # média simples de F, Cl, Br, I
    "DU":  0.00,
}


# ============================================================================
# PARSING DE NOMES DE COLUNA
# ============================================================================

def parse_pair_from_column(col_name):
    """
    Extrai os elementos do par a partir do nome da coluna.
    
    Formato esperado: ch1_ELEMA_ELEMB_SHELL
    Exemplos:
      ch1_C_O_5   → ('C', 'O')
      ch1_HAX_DU_12 → ('HAX', 'DU')
      ch1_H_H_0   → ('H', 'H')
    """
    # Remove prefixo ch1_
    name = col_name
    for prefix in ['ch1_', 'ch2_', 'ch3_', 'chEN_', 'chPOL_']:
        if name.startswith(prefix):
            name = name[len(prefix):]
            break

    # O sufixo é _SHELL (um número)
    # O nome restante é ELEMA_ELEMB_SHELL
    # Precisamos separar considerando que HAX e DU são nomes válidos
    parts = name.split('_')

    # Último part é o shell number
    shell = parts[-1]

    # Os parts restantes formam ELEMA_ELEMB
    remaining = parts[:-1]

    if len(remaining) == 2:
        # Caso simples: H_C, C_O, P_S, etc.
        return remaining[0], remaining[1]
    elif len(remaining) == 3:
        # Um dos elementos é HAX ou DU (que não contém _)
        # Testa combinações possíveis
        # Pode ser: HAX_C ou C_HAX ou DU_H ou H_DU
        for split in range(1, len(remaining)):
            elem_a = '_'.join(remaining[:split])
            elem_b = '_'.join(remaining[split:])
            if elem_a in CHI and elem_b in CHI:
                return elem_a, elem_b
    elif len(remaining) == 4:
        # Ambos são multi-part: HAX_HAX, HAX_DU, DU_HAX, DU_DU
        # Mas HAX e DU não têm _ então isso não acontece
        # A menos que haja algo inesperado
        pass

    # Fallback: tenta as combinações conhecidas
    elements = ["H", "C", "O", "N", "P", "S", "HAX", "DU"]
    name_no_shell = '_'.join(remaining)
    for e1 in elements:
        if name_no_shell.startswith(e1 + '_'):
            e2_candidate = name_no_shell[len(e1)+1:]
            if e2_candidate in elements:
                return e1, e2_candidate

    raise ValueError(f"Não consegui parsear par de '{col_name}' (remaining={remaining})")


# ============================================================================
# GERAÇÃO DOS CANAIS
# ============================================================================

def generate_physchem_channels(df, ch1_cols):
    """
    Gera colunas chEN_* e chPOL_* a partir das colunas ch1_*.
    Retorna DataFrame com as novas colunas.
    """
    en_data = {}
    pol_data = {}

    for col in ch1_cols:
        elem_a, elem_b = parse_pair_from_column(col)

        # Calcula pesos
        w_en  = abs(CHI[elem_a] - CHI[elem_b])
        w_pol = ALPHA_POL[elem_a] * ALPHA_POL[elem_b]

        # Novo nome de coluna
        suffix = col.replace('ch1_', '')
        en_col  = f"chEN_{suffix}"
        pol_col = f"chPOL_{suffix}"

        # Multiplica contagem × peso
        en_data[en_col]  = df[col].values * w_en
        pol_data[pol_col] = df[col].values * w_pol

    df_en  = pd.DataFrame(en_data, index=df.index)
    df_pol = pd.DataFrame(pol_data, index=df.index)

    return df_en, df_pol


def add_ch1_prefix_if_missing(df):
    """
    Detecta se as colunas de features estão sem prefixo ch1_ e adiciona.
    CSVs de 1 canal têm colunas como H_H_0, C_C_5, etc.
    CSVs de 2+ canais têm ch1_H_H_0, ch1_C_C_5, etc.
    """
    ch1_cols = [c for c in df.columns if c.startswith('ch1_')]
    if ch1_cols:
        return df  # já tem prefixo

    # Identifica colunas de features (formato: ELEM_ELEM_NUM, ex: H_H_0, C_O_5, HAX_DU_59)
    elements = {"H", "C", "O", "N", "P", "S", "HAX", "DU"}
    rename_map = {}
    for col in df.columns:
        parts = col.split('_')
        if len(parts) >= 3 and parts[-1].isdigit():
            # Testa se começa com um par de elementos válido
            for split in range(1, len(parts) - 1):
                elem_a = '_'.join(parts[:split])
                elem_b = '_'.join(parts[split:-1])
                if elem_a in elements and elem_b in elements:
                    rename_map[col] = f"ch1_{col}"
                    break

    if rename_map:
        df = df.rename(columns=rename_map)
        print(f"    Prefixo ch1_ adicionado a {len(rename_map)} colunas")

    return df


def process_csv(csv_path, output_path):
    """
    Lê CSV com ch1_* (ou sem prefixo), gera chEN_* e chPOL_*, salva CSV de 3 canais.
    """
    df = pd.read_csv(csv_path, index_col=0)

    # Adiciona prefixo ch1_ se necessário
    df = add_ch1_prefix_if_missing(df)

    # Identifica colunas
    ch1_cols = [c for c in df.columns if c.startswith('ch1_')]
    target_col = None
    for candidate in ['pKa', 'affinity', 'pka']:
        if candidate in df.columns:
            target_col = candidate
            break

    if not ch1_cols:
        raise ValueError(f"Nenhuma coluna ch1_* encontrada em {csv_path}")

    # Gera canais
    df_en, df_pol = generate_physchem_channels(df, ch1_cols)

    # Monta CSV de saída: ch1 + chEN + chPOL + pKa
    df_out = df[ch1_cols].copy()
    df_out = pd.concat([df_out, df_en, df_pol], axis=1)
    if target_col:
        df_out[target_col] = df[target_col]

    df_out.to_csv(output_path, float_format="%.4f")

    # Estatísticas
    nz_en  = int((df_en != 0).sum().sum())
    nz_pol = int((df_pol != 0).sum().sum())
    nz_ch1 = int((df[ch1_cols] != 0).sum().sum())

    return len(df_out), nz_ch1, nz_en, nz_pol


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Gera canais de eletronegatividade e polarizabilidade "
                    "a partir do Canal 1 do OnionNet."
    )
    parser.add_argument("-train", required=True, help="CSV de treino")
    parser.add_argument("-val", required=True, help="CSV de validação")
    parser.add_argument("-test", required=True, help="CSV de teste")
    parser.add_argument("-outdir", default="data_3ch_physchem",
                        help="Diretório de saída")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Verifica última coluna de cada CSV antes de qualquer processamento
    print("=" * 60)
    print("  VERIFICAÇÃO DOS CSVs DE ENTRADA")
    print("=" * 60)
    all_ok = True
    for name, path in [("Train", args.train), ("Val", args.val), ("Test", args.test)]:
        df_check = pd.read_csv(path, index_col=0, nrows=1)
        last_col = df_check.columns[-1]
        n_cols = len(df_check.columns)
        is_pka = last_col.lower() in ['pka', 'affinity']
        status = "✓" if is_pka else "✗"
        print(f"  {status} {name}: {path}")
        print(f"    {n_cols} colunas, última coluna: '{last_col}'")
        if not is_pka:
            print(f"    ⚠ ATENÇÃO: última coluna deveria ser 'pKa' ou 'affinity'")
            all_ok = False

    if not all_ok:
        print(f"\n  ✗ Última coluna inválida em um ou mais CSVs.")
        print(f"    O script espera que a coluna target (pKa) seja a última.")
        print(f"    Verifique seus dados e tente novamente.")
        sys.exit(1)

    print(f"\n  ✓ Todos os CSVs validados.\n")

    # Mostra tabela de pesos
    print("=" * 60)
    print("  GERAÇÃO DE CANAIS FÍSICO-QUÍMICOS")
    print("=" * 60)
    print(f"\n  {'Par':<10} {'|Δχ|':>8} {'α_A×α_B':>10}")
    print(f"  {'-'*10} {'-'*8} {'-'*10}")

    elements = ["H", "C", "O", "N", "P", "S", "HAX", "DU"]
    # Mostra apenas os pares mais relevantes
    shown = 0
    for a in elements:
        for b in elements:
            w_en = abs(CHI[a] - CHI[b])
            w_pol = ALPHA_POL[a] * ALPHA_POL[b]
            if w_en > 0.5 or w_pol > 3.0 or (a == b and a in ['C', 'O', 'N']):
                print(f"  {a+'-'+b:<10} {w_en:>8.3f} {w_pol:>10.3f}")
                shown += 1
    print(f"  ... ({8*8} pares totais, mostrando {shown} relevantes)")

    # Processa cada split
    print(f"\n  Processando CSVs:")
    for name, path in [("Train", args.train), ("Val", args.val), ("Test", args.test)]:
        basename = os.path.basename(path)
        # Gera nome de saída
        out_name = basename.replace("_1ch", "_3ch_physchem").replace("_2ch", "_3ch_physchem")
        if "_3ch_physchem" not in out_name:
            out_name = out_name.replace(".csv", "_3ch_physchem.csv")
        out_path = os.path.join(args.outdir, out_name)

        n, nz1, nz_en, nz_pol = process_csv(path, out_path)
        print(f"    {name}: {n} complexos → {out_path}")
        print(f"      ch1: {nz1} não-zero | chEN: {nz_en} não-zero | chPOL: {nz_pol} não-zero")

    print(f"\n  Pronto! CSVs em '{args.outdir}/'")
    print(f"  Prefixos: ch1_* (geométrico), chEN_* (eletroneg.), chPOL_* (polariz.)")
    print(f"\n  ATENÇÃO: para treinar, o script de treinamento deve ler")
    print(f"  os prefixos 'ch1_', 'chEN_', 'chPOL_' em vez de 'ch1_', 'ch2_', 'ch3_'.")
    print(f"  Ou renomeie os prefixos no CSV para ch1/ch2/ch3.")


if __name__ == "__main__":
    main()
