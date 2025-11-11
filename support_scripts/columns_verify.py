import pandas as pd

df = pd.read_csv("/content/output_features.csv")

# Verificar o nome da última coluna
print("Última coluna:", df.columns[-1])

# Verificar se é mesmo 'affinity'
if df.columns[-1] == 'affinity':
    print(" A coluna 'affinity' está corretamente posicionada como a última.")
else:
    print(" A última coluna não é 'affinity'.")

# Verificação de linhas
df[['complex_id', 'affinity']].head(2321)
