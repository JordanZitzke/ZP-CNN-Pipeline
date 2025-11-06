import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np

# --- 1. Definições ---

# Arquivos de entrada (os arquivos que você me enviou)
file_train_val = "train_val_features_with_affinity.csv"
file_test = "core_set_features_with_affinity.csv"

# Arquivos de saída (que serão criados)
output_train_file = "training_set_90_10.csv"
output_val_file = "validation_set_90_10.csv"

# Coluna usada para identificar complexos únicos
id_column = "complex_id"

# Proporção da divisão (10% para validação, 90% para treino)
validation_size = 0.1 
# Usamos um random_state para que a divisão seja sempre a mesma
random_state = 42 

print(f"Iniciando o processo de divisão 90/10...")

# --- 2. Carregar os Dados ---
try:
    df_train_val = pd.read_csv(file_train_val)
    df_test = pd.read_csv(file_test)
    print(f"Arquivos '{file_train_val}' e '{file_test}' carregados.")
except Exception as e:
    print(f"ERRO: Não foi possível carregar os arquivos: {e}")
    exit() 

# --- 3. Verificar se a coluna de ID existe ---
if id_column not in df_train_val.columns or id_column not in df_test.columns:
    print(f"ERRO: A coluna '{id_column}' não foi encontrada em um ou ambos os arquivos.")
    exit()

# --- 4. Verificação de Vazamento (Pré-divisão) ---
# Esta é a etapa mais importante para evitar vazamento com o conjunto de TESTE.

# Obter a lista de IDs únicos do conjunto de TESTE (core_set)
test_ids_set = set(df_test[id_column].unique())

# Obter a lista de IDs únicos do conjunto de TREINO/VALIDAÇÃO (original)
original_train_val_ids_set = set(df_train_val[id_column].unique())

print(f"\n--- Verificação de Vazamento (Pré-divisão) ---")
print(f"Complexos únicos no conjunto de teste (core_set): {len(test_ids_set)}")
print(f"Complexos únicos no conjunto de treino/validação (original): {len(original_train_val_ids_set)}")

# Encontrar quais IDs estão vazando (presentes em ambos)
leaked_ids = original_train_val_ids_set.intersection(test_ids_set)

if len(leaked_ids) > 0:
    print(f"\nALERTA: Foram encontrados {len(leaked_ids)} complexos do conjunto de teste no seu conjunto de treino/validação.")
    print("Estes complexos serão REMOVIDOS do conjunto de treino/validação para garantir a integridade.")
    
    # Criar o DataFrame de treino/validação limpo
    df_train_val_clean = df_train_val[~df_train_val[id_column].isin(leaked_ids)].copy()
else:
    print("\n✅ Verificação pré-divisão: Nenhum complexo do 'core_set' (teste) foi encontrado em 'train_val'.")
    df_train_val_clean = df_train_val.copy()

# --- 5. Dividir o conjunto limpo (Split 90/10) ---

# A divisão é feita com base nos IDs únicos, não nas linhas
unique_ids_to_split = df_train_val_clean[id_column].unique()

print(f"\nDividindo {len(unique_ids_to_split)} complexos únicos em treino (90%) e validação (10%)...")

# Usar train_test_split para dividir a *lista de IDs*
train_ids, val_ids = train_test_split(
    unique_ids_to_split,
    test_size=validation_size,
    random_state=random_state
)

# Converter para sets (conjuntos) para a verificação final
train_ids_set = set(train_ids)
val_ids_set = set(val_ids)

# Criar os DataFrames finais filtrando com base nos IDs
df_train = df_train_val_clean[df_train_val_clean[id_column].isin(train_ids_set)]
df_val = df_train_val_clean[df_train_val_clean[id_column].isin(val_ids_set)]

# --- 6. Salvar os Novos CSVs ---
df_train.to_csv(output_train_file, index=False)
df_val.to_csv(output_val_file, index=False)

print(f"\nArquivos salvos:")
print(f"   - Conjunto de Treino: {output_train_file} ({len(df_train)} linhas)")
print(f"   - Conjunto de Validação: {output_val_file} ({len(df_val)} linhas)")


# --- 7. Verificação Final de Exclusividade (Sua solicitação) ---
print("\n--- Verificação Final de Exclusividade (Comparando TODOS os conjuntos) ---")

# Comparar Treino vs. Validação
check_train_val = train_ids_set.intersection(val_ids_set)
print(f"Complexos em Treino E Validação: {len(check_train_val)}")

# Comparar Treino vs. Teste
check_train_test = train_ids_set.intersection(test_ids_set)
print(f"Complexos em Treino E Teste: {len(check_train_test)}")

# Comparar Validação vs. Teste
check_val_test = val_ids_set.intersection(test_ids_set)
print(f"Complexos em Validação E Teste: {len(check_val_test)}")

if len(check_train_val) == 0 and len(check_train_test) == 0 and len(check_val_test) == 0:
    print("✅ SUCESSO: Todos os três conjuntos (Treino, Validação, Teste) são 100% mutuamente exclusivos.")
else:
    print("❌ FALHA: Foi detectada sobreposição de dados entre os conjuntos.")

print("\n--- Processo Concluído ---")