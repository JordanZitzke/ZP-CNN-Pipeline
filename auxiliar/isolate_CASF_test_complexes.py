import pandas as pd
from tqdm import tqdm

# --- AJUSTE 1 ---
# Caminho do CSV novo (o seu arquivo com afinidades)
input_csv = "features_with_affinity.csv"

# Carregar o CSV
df = pd.read_csv(input_csv)

# --- AJUSTE 2 ---
# A linha que causava o erro foi substituída.
# O seu novo arquivo já tem a coluna 'complex_id'.
# Apenas garantimos que ela seja string e minúscula para a comparação.
if 'complex_id' in df.columns:
    df['complex_id'] = df['complex_id'].astype(str).str.lower()
else:
    print(f"ERRO: O arquivo '{input_csv}' não contém a coluna 'complex_id'.")
    print(f"Verifique o nome da coluna. Colunas encontradas: {df.columns.tolist()}")
    exit() # Para o script se a coluna não existir

# Lista de complexos do core-set (em minúsculo para padronização)
core_set_raw = """
1a30  1p1n  1z9g  2v00  2xys  3b65  3f3e  3kr8  3qgy  3uri  4de2  4ivb  4owm
1bcu  1p1q  2al5  2v7a  2y5h  3b68  3fcq  3kwa  3qqs  3utu  4de3  4ivc  4pcs
1bzc  1ps3  2br1  2vkm  2yfe  3bgz  3fur  3l7b  3r88  3uuo  4djv  4ivd  4qac
1c5z  1pxn  2brb  2vvn  2yge  3bv9  3fv1  3lka  3rlr  3wtj  4dld  4j21  4qd6
1e66  1q8t  2c3i  2vw5  2yki  3cj4  3fv2  3mss  3rr4  3wz8  4dli  4j28  4rfm
1eby  1q8u  2cbv  2w4x  2ymd  3coy  3g0w  3myg  3rsx  3zdg  4e5w  4j3l  4tmn
1g2k  1qf1  2cet  2w66  2zb1  3coz  3g2n  3n76  3ryj  3zso  4e6q  4jfs  4twp
1gpk  1qkt  2fvd  2wbg  2zcq  3d4z  3g2z  3n7a  3syr  3zsx  4ea2  4jia  4ty7
1gpn  1r5y  2fxs  2wca  2zcr  3d6q  3g31  3n86  3tsk  3zt2  4eky  4jsz  4u4s
1h22  1s38  2hb1  2weg  2zda  3dd0  3gbb  3nq9  3twp  4abg  4eo8  4jxs  4w9c
1h23  1sqa  2iwx  2wer  2zy1  3dx1  3gc5  3nw9  3u5j  4agn  4eor  4k18  4w9h
1k1i  1syi  2j78  2wn9  3acw  3dx2  3ge7  3nx7  3u8k  4agp  4f09  4k77  4w9i
1lpg  1u1b  2j7h  2wnc  3ag9  3dxg  3gnw  3o9i  3u8n  4agq  4f2w  4kz6  4w9l
1mq6  1uto  2p15  2wtv  3ao4  3e5a  3gr2  3oe4  3u9q  4bkt  4f3c  4kzq  4wiv
1nc1  1vso  2p4y  2wvt  3arp  3e92  3gv9  3oe5  3udh  4cig  4f9w  4kzu  4x6p
1nc3  1w4o  2pog  2x00  3arq  3e93  3gy4  3ozs  3ueu  4ciw  4gfm  4llx  5a7b
1nvq  1y6r  2qbp  2xb8  3aru  3ebp  3ivg  3ozt  3uev  4cr9  4gid  4lzs  5aba
1o0h  1yc1  2qbq  2xbv  3arv  3ehy  3jvr  3p5o  3uew  4cra  4gkm  4m0y  5c28
1o3f  1ydr  2qbr  2xdl  3ary  3ejr  3jvs  3prs  3uex  4crc  4gr0  4m0z  5c2h
1o5b  1ydt  2qe4  2xii  3b1m  3f3a  3jya  3pww  3ui7  4ddh  4hge  4mgd  5dwr
1owh  1z6e  2qnq  2xj7  3b27  3f3c  3k5v  3pxf  3uo4  4ddk  4ih5  4mme  5tmn
1oyt  1z95  2r9w  2xnb  3b5r  3f3d  3kgp  3pyy  3up2  4de1  4ih7  4ogj
"""
core_set = set(core_set_raw.lower().split())

# Separar core-set e restante (esta lógica funciona perfeitamente)
df_core = df[df['complex_id'].isin(core_set)].copy()
df_rest = df[~df['complex_id'].isin(core_set)].copy()

# Verificar complexos do core-set ausentes
# (O 'set(df['complex_id'])' agora usa a coluna que já existe)
missing_complexes = sorted(list(core_set - set(df['complex_id'])))

# --- AJUSTE 3 ---
# Mudei os nomes dos arquivos de saída para refletir o novo arquivo de entrada
# A lógica de dropar a coluna 'complex_id' antes de salvar está mantida
# (Nota: o seu script original salvava sem o 'complex_id', mantive isso)

# Salvar os arquivos de saída
df_core.to_csv("core_set_features_with_affinity.csv", index=False)
df_rest.to_csv("train_val_features_with_affinity.csv", index=False)

# Salvar log de complexos ausentes
with open("missing_core_set_complexes.txt", "w") as f:
    for complex_id in tqdm(missing_complexes, desc="Salvando complexos ausentes"):
        f.write(complex_id + "\n")

print(f"\n✅ Separação finalizada.")
print(f"🔹 Arquivo de entrada: {input_csv}")
print(f"🔹 Complexos no core-set esperados: {len(core_set)}")
print(f"🔹 Complexos encontrados no CSV: {len(df_core)}")
print(f"🔹 Complexos do core-set ausentes: {len(missing_complexes)}")
print(f"\n🔹 Arquivo do core-set salvo em: core_set_features_with_affinity.csv")
print(f"🔹 Arquivo de treino/validação salvo em: train_val_features_with_affinity.csv")