#!/usr/bin/env python3
"""
Script para organizar arquivos PDB em uma estrutura de diretórios DATA_PLIP.
Cria subpastas para TRAIN, VAL, TEST e ALL, copiando os arquivos listados nos .txt fornecidos.
"""

import logging
import shutil
from pathlib import Path
from typing import List, Dict

# Configuração de logging para feedback profissional em tempo real
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S'
)

def ler_caminhos_pdb(arquivo_txt: Path) -> List[Path]:
    """
    Lê um arquivo .txt e retorna uma lista de Path válidos que terminam com '_complex.pdb'.
    Ignora linhas vazias e alerta sobre arquivos que não existem no disco.
    """
    caminhos = []
    if not arquivo_txt.exists():
        logging.warning(f"Arquivo de lista não encontrado: {arquivo_txt}")
        return caminhos

    with arquivo_txt.open('r', encoding='utf-8') as f:
        for linha_num, linha in enumerate(f, start=1):
            caminho_str = linha.strip()
            if not caminho_str.endswith('_complex.pdb'):
                continue
            
            p = Path(caminho_str)
            if p.is_file():
                caminhos.append(p)
            else:
                logging.warning(f"[Linha {linha_num}] Arquivo não encontrado no disco: {p}")
                
    return caminhos

def copiar_para_pasta(fontes: List[Path], destino: Path) -> int:
    """
    Cria o diretório de destino (se necessário) e copia os arquivos.
    Preserva metadados com shutil.copy2 e evita cópias redundantes.
    """
    destino.mkdir(parents=True, exist_ok=True)
    copiados = 0
    
    for src in fontes:
        dst = destino / src.name
        
        # Só copia se não existir ou se o original for mais recente
        if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime:
            try:
                shutil.copy2(src, dst)
                copiados += 1
            except PermissionError:
                logging.error(f"Permissão negada ao copiar: {src.name}")
            except Exception as e:
                logging.error(f"Falha inesperada ao copiar {src.name}: {e}")
                
    return copiados

def main() -> None:
    logging.info("🚀 Iniciando organização dos arquivos PDB...")

    # 1. Definir arquivos de entrada
    # >>> ALTERE: listas de complexos (uma linha por caminho de <pdb>_complex.pdb),
    #     geradas por 01_preparacao/pipeline_onionnet.py (arquivos complexes_*.dat)
    arquivos_lista = {
        'TRAIN': Path('complexes_train_relaxed_dat.txt'),
        'VAL':   Path('complexes_val_relaxed_dat.txt'),
        'TEST':  Path('complexes_test_dat.txt')
    }

    # 2. Ler e validar caminhos
    listas_caminhos: Dict[str, List[Path]] = {
        k: ler_caminhos_pdb(v) for k, v in arquivos_lista.items()
    }
    for k, v in listas_caminhos.items():
        logging.info(f"📂 {k}: {len(v)} arquivos válidos encontrados.")

    # 3. Definir estrutura de saída
    # >>> ALTERE: pasta onde os PDBs serão organizados para o PLIP
    dir_base = Path('DATA_PLIP')
    dirs_saida = {
        'TRAIN_PLIP': dir_base / 'TRAIN_PLIP',
        'VAL_PLIP':   dir_base / 'VAL_PLIP',
        'TEST_PLIP':  dir_base / 'TEST_PLIP',
        'ALL_PLIP':   dir_base / 'ALL_PLIP'
    }

    # 4. Copiar para pastas específicas
    logging.info("\n⬇️  Copiando para pastas de splits...")
    copiar_para_pasta(listas_caminhos['TRAIN'], dirs_saida['TRAIN_PLIP'])
    copiar_para_pasta(listas_caminhos['VAL'],   dirs_saida['VAL_PLIP'])
    copiar_para_pasta(listas_caminhos['TEST'],  dirs_saida['TEST_PLIP'])

    # 5. Copiar para ALL_PLIP (removendo duplicatas caso haja sobreposição entre splits)
    logging.info("\n⬇️  Unindo e copiando para ALL_PLIP...")
    # dict.fromkeys() preserva ordem de inserção e remove duplicatas (Python 3.7+)
    todos_unicos = list(dict.fromkeys(
        listas_caminhos['TRAIN'] + listas_caminhos['VAL'] + listas_caminhos['TEST']
    ))
    total_all = copiar_para_pasta(todos_unicos, dirs_saida['ALL_PLIP'])

    logging.info("\n✅ Processo finalizado com sucesso!")
    logging.info(f"📊 Resumo: {len(todos_unicos)} arquivos únicos organizados em {dir_base.absolute()}")

if __name__ == '__main__':
    main()