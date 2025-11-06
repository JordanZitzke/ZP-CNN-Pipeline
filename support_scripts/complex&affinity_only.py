import pandas as pd
import re

# Nome do arquivo de entrada
file_name = 'INDEX_refined_data.2020'
data_to_write = []
last_line_parts = [] # Buffer para lidar com linhas quebradas

try:
    with open(file_name, 'r') as f:
        for line in f:
            line = line.strip()
            
            # Pular linhas de cabeçalho e linhas vazias
            if line.startswith('#') or not line:
                continue
                
            parts = line.split()
            
            if not parts:
                continue
                
            # Verificar se a primeira parte parece um código PDB (4 caracteres, alfanumérico)
            is_main_line = False
            if len(parts[0]) == 4 and parts[0].isalnum():
                is_main_line = True
                
            if is_main_line:
                # Esta é uma nova entrada.
                # Primeiro, verificar se temos uma linha pendente (como '2r58  2.00  2007')
                if last_line_parts:
                    # Combinar com as partes da linha atual (que são a continuação)
                    combined_parts = last_line_parts + parts
                    if len(combined_parts) >= 4:
                        try:
                            complex_id = combined_parts[0]
                            affinity = combined_parts[3]
                            # Verificar se a afinidade é um número antes de adicionar
                            float(affinity) 
                            data_to_write.append({'complex_id': complex_id, 'affinity': affinity})
                        except (ValueError, IndexError):
                            # Ignorar se a combinação não formar uma entrada válida
                            pass
                    # Limpar o buffer, quer tenhamos tido sucesso ou não
                    last_line_parts = []
                
                # Agora, processar a linha atual
                if len(parts) >= 4:
                    # Esta é uma linha completa (ou quase completa)
                    try:
                        complex_id = parts[0]
                        affinity = parts[3]
                        # Verificar se a afinidade é um número
                        float(affinity)
                        data_to_write.append({'complex_id': complex_id, 'affinity': affinity})
                    except (ValueError, IndexError):
                        # A 4ª parte não é um número, pode ser uma linha incompleta
                        # Armazenar e esperar pela próxima linha
                        last_line_parts = parts
                else:
                    # Esta é uma linha incompleta (como '2r58 2.00 2007')
                    # Armazenar e esperar pela próxima linha
                    last_line_parts = parts
                    
            elif last_line_parts:
                # Esta é uma linha de continuação (como '2.00  Kd=10mM...')
                # e temos uma linha principal pendente (como '2r58  2.00  2007')
                combined_parts = last_line_parts + parts
                if len(combined_parts) >= 4:
                    try:
                        complex_id = combined_parts[0]
                        affinity = combined_parts[3]
                        # Verificar se a afinidade é um número
                        float(affinity)
                        data_to_write.append({'complex_id': complex_id, 'affinity': affinity})
                    except (ValueError, IndexError):
                        # Provavelmente era uma linha de lixo como (GF4)
                        pass 
                # Limpar o buffer, já processamos (ou era lixo)
                last_line_parts = []
            
            # Se não for uma linha principal e não houver linha pendente,
            # é uma linha de continuação órfã (como (GF4)), então ignoramos.

    # Criar DataFrame com os dados coletados
    df = pd.DataFrame(data_to_write)
    
    # Salvar em CSV
    output_csv = 'complex_affinity.csv'
    df.to_csv(output_csv, index=False)
    
    print(f"Arquivo CSV '{output_csv}' criado com sucesso.")

except FileNotFoundError:
    print(f"Erro: O arquivo '{file_name}' não foi encontrado.")
except Exception as e:
    print(f"Ocorreu um erro: {e}")
