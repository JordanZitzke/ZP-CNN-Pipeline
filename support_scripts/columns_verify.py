import pandas as pd

# Ler o CSV (pode levar alguns segundos por causa das milhares de colunas)
df = pd.read_csv("/content/output_features.csv")

# Verificar o nome da última coluna
print("Última coluna:", df.columns[-1])

# Verificar se é mesmo 'affinity'
if df.columns[-1] == 'affinity':
    print("✅ A coluna 'affinity' está corretamente posicionada como a última.")
else:
    print("⚠️ A última coluna não é 'affinity'.")

# Ver algumas linhas com essa coluna
df[['complex_id', 'affinity']].head(2321)
