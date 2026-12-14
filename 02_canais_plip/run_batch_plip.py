import os
import glob
import subprocess
import sys  # <--- Importante para chamar o Python atual
from tqdm import tqdm
from multiprocessing import Pool

# --- CONFIGURAÇÕES ---
# >>> ALTERE: pasta com os PDBs unificados (saída de generate_path_for_plip.py, subpasta ALL_PLIP)
INPUT_DIR = "/caminho/para/DATA_PLIP/ALL_PLIP"
# >>> ALTERE: pasta onde o PLIP salva um relatório XML por complexo
OUTPUT_DIR = "/caminho/para/RESULTS_PLIP"

def process_complex(pdb_file):
    try:
        filename = os.path.basename(pdb_file)
        pdb_id = filename.split('_')[0]
        
        # Cria pasta específica
        current_out_dir = os.path.join(OUTPUT_DIR, pdb_id)
        os.makedirs(current_out_dir, exist_ok=True)
        
        # --- CORREÇÃO AQUI ---
        # Em vez de chamar "plip", chamamos o python atual para executar o módulo plip.plipcmd
        # Isso garante que ele use a biblioteca instalada no seu ambiente
        cmd = [
            sys.executable, "-m", "plip.plipcmd", 
            "-f", pdb_file, 
            "-o", current_out_dir, 
            "-x", "-t", "-q"
        ]
        
        subprocess.run(cmd, check=True)
        return True
        
    except subprocess.CalledProcessError:
        return f"Erro: O PLIP falhou ao processar {filename} (arquivo corrompido ou incompatível?)"
    except Exception as e:
        return f"Erro genérico em {filename}: {e}"

if __name__ == "__main__":
    # Verifica se existe algum arquivo
    search_path = os.path.join(INPUT_DIR, "*_complex.pdb")
    files = glob.glob(search_path)
    
    if not files:
        print(f"ERRO: Nenhum arquivo encontrado em {search_path}")
        sys.exit(1)
        
    print(f"Iniciando processamento de {len(files)} complexos...")
    print(f"Entrada: {INPUT_DIR}")
    print(f"Saída: {OUTPUT_DIR}")
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Processamento paralelo
    # Se ainda der erro, troque 'with Pool() as p:' por um loop simples para debug
    with Pool() as p:
        results = list(tqdm(p.imap(process_complex, files), total=len(files)))
    
    # Relatório
    errors = [res for res in results if res is not True]
    
    if errors:
        print(f"\nConcluído com {len(errors)} erros.")
        with open("plip_errors_v2.log", "w") as f:
            for err in errors:
                f.write(err + "\n")
        print("Verifique 'plip_errors_v2.log'.")
    else:
        print("\nSucesso total! Todos os arquivos XML foram gerados.")
