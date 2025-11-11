[![Status](https://img.shields.io/badge/Status-Development-yellow)]()
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)


# ZP-SFCNN 🧠
## Preparação do ambiente
Primeiramente clone este repositório para sua máquina

``` git clone https://github.com/JordanZitzke/ZP-CNN-Pipeline.git ```

Após, é recomendável que se instale o conda.

### Instalando o Miniconda

Atualizando pacotes:

``` 
sudo apt update
sudo apt upgrade
```
Baixando o Miniconda:

```wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh```

Torne o script executável:

```chmod +x Miniconda3-latest-Linux-x86_64.sh```

Instale o Miniconda:

```./Miniconda3-latest-Linux-x86_64.sh```

Configura o Conda:

```source ~/miniconda3/etc/profile.d/conda.sh```

### Crie o ambiente conda através do *.yaml*

Isso irá instalar todas as dependências necessárias:

```conda env create -f onet_env.yaml```



Ative o novo ambiente criado (*o nome do ambiente pode ser trocado no arquivo .yaml*):

```conda activate <nome_do_ambiente>```

# Preparação dos dados

Através de um conjunto de scripts os complexos serão preparados para o treinamento, execute-os de forma sequêncial um após o outro (o fluxograma no início da seção pode ajudar):

```
# Prepara os complexos proteína-ligante e gera um arquivo com os caminhos deles
python prepare_complex.py <caminho_dos_dados_do_PDBbind>

# Recebe como entrada o complexes.dat que contém o caminho dos complexos preparados no passo anterior e retorna a tabela de features
python generate_features.py -inp complexes.dat -out output_features.csv

# Adiciona a coluna de afinidade na tabela gerada, essas afinidades foram retiradas do arquivo 'INDEX_refined_data.2020' contido na pasta 'INDEX' baixada do PDBbind
# COMPLEMENTANDO: um script para extrair as afinidades do 'INDEX_refined_data.2020' pode ser encontrado na pasta 'support_scripts' com nome de 'complex&affinity_only.py'
python add_affinity_column.py

# Isola os complexos do CASF já gerando o conjunto de testes
python isolate_CASF_test_complexes.py

# Separa em conjuntos de treino e validação
python split_train_val.py

# Treina o modelo com os hiperparâmetros (podem ser ajustados na linha de comando ou no código, respeitando hierarquia)
python train.py

-fn_train train.csv \
-fn_validate val.csv \
-fn_test test.csv \
-y_col affinity \
-epochs 100 
-batch 128 \
-dropout 0.1 \
-alpha 0.1 \
-out model_output/
 
```

### Fluxograma representativo:

<div align="center">
  <img src="imagens/1.png" alt="Fluxograma 1: prepare_complex.py gera complexes.dat" width="400"/>
</div>

---

<div align="center">
  <img src="imagens/2.png" alt="Fluxograma 2: generate_features.py usa complexes.dat para gerar output_features.csv" width="400"/>
</div>

---

<div align="center">
  <img src="imagens/3.png" alt="Fluxograma 3: python add_affinity_column.py adiciona a afinidade" width="400"/>
</div>

---

<div align="center">
  <img src="imagens/4.png" alt="Fluxograma 4: python isolate_CASF_test_complexes.py isola os complexos CASF" width="400"/>
</div>

---

<div align="center">
  <img src="imagens/5.png" alt="Fluxograma 5: python split_train_val.py separa os conjuntos" width="400"/>
</div>

---

<div align="center">
  <img src="imagens/6.png" alt="Fluxograma 6: python train.py script de treinameno" width="400"/>
</div>











