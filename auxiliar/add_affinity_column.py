import pandas as pd

# Nomes dos CSVs
features_file = "output_features.csv"
labels_file = "complex_affinity.csv"
output_file = "features_with_affinity.csv"

# Carrega os datasets
try:
    df_features = pd.read_csv(features_file)
    df_labels = pd.read_csv(labels_file)

    print(f"Arquivo '{features_file}' carregado com {df_features.shape[0]} linhas e {df_features.shape[1]} colunas.")
    print(f"Arquivo '{labels_file}' carregado com {df_labels.shape[0]} linhas e {df_labels.shape[1]} colunas.")

    # Verifica a existência de 'complex_id'
    if 'complex_id' not in df_features.columns:
        print(f"Erro: A coluna 'complex_id' não foi encontrada em {features_file}.")
    elif 'complex_id' not in df_labels.columns:
        print(f"Erro: A coluna 'complex_id' não foi encontrada em {labels_file}.")
    else:
        
        df_merged = pd.merge(df_features, df_labels, on='complex_id', how='left')
        df_merged.to_csv(output_file, index=False)

        print(f"\nArquivo '{output_file}' criado com sucesso.")
        print(f"O DataFrame final tem {df_merged.shape[0]} linhas e {df_merged.shape[1]} colunas.")
        print("A coluna 'affinity' foi adicionada ao final.")

except FileNotFoundError as e:
    print(f"Erro: Arquivo não encontrado. Verifique os nomes dos arquivos. {e}")
except Exception as e:
    print(f"Ocorreu um erro inesperado: {e}")
