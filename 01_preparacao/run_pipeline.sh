#!/bin/bash
# =============================================================================
# run_pipeline.sh - Orquestra o pipeline completo do OnionNet
#
# Etapa 1: pipeline_onionnet.py (prepara PDBs + filtra + split + labels)
# Etapa 2: generate_features.py (gera features para cada split)
# Etapa 3: merge_features_labels.py (junta features + pKa → CSVs finais)
#
# Uso:
#   bash run_pipeline.sh
#
# Ajuste os caminhos abaixo antes de rodar!
# =============================================================================

set -e

# ===================== CONFIGURAÇÃO - AJUSTE AQUI =====================
# >>> ALTERE: pasta com uma subpasta por complexo do PDBbind v2020 (general + refined),
#     cada uma com <pdb>_protein.pdb e <pdb>_ligand.mol2 / .sdf
MERGE_DATA="${MERGE_DATA:-/caminho/para/PDBbind_v2020}"
# >>> ALTERE: pasta coreset/ do pacote CASF-2016 (uma subpasta por complexo de teste)
CASF_DIR="${CASF_DIR:-/caminho/para/CASF-2016/coreset}"
# >>> ALTERE: caminho dos arquivos INDEX do PDBbind v2020 (pasta index/ do download)
INDEX_GENERAL="INDEX_general_PL_data.2020"
INDEX_REFINED="INDEX_refined_data.2020"
MODE="relaxed"                    # 'strict' ou 'relaxed'
OUTPUT_DIR="./output_${MODE}"
LIG_CODE="LIG"                    # nome do resíduo do ligante
SEED=42
N_VAL=1000
# ======================================================================

echo "============================================================"
echo "  OnionNet Pipeline Completo"
echo "  Modo: ${MODE}"
echo "============================================================"

# --- Etapa 1: Preparar complexos + filtrar + split ---
echo ""
echo ">>> ETAPA 1: Preparando complexos e gerando splits..."
python pipeline_onionnet.py \
    --merge_data "${MERGE_DATA}" \
    --casf_dir "${CASF_DIR}" \
    --index_general "${INDEX_GENERAL}" \
    --index_refined "${INDEX_REFINED}" \
    --output_dir "${OUTPUT_DIR}" \
    --mode "${MODE}" \
    --n_val ${N_VAL} \
    --seed ${SEED}

# Verifica se os .dat têm conteúdo
for SPLIT in train_${MODE} val_${MODE} test; do
    DAT="${OUTPUT_DIR}/complexes_${SPLIT}.dat"
    if [ ! -s "$DAT" ]; then
        echo "ERRO: ${DAT} está vazio. Verifique os erros em ${OUTPUT_DIR}/errors_${MODE}.log"
        exit 1
    fi
    echo "  ${SPLIT}: $(wc -l < "$DAT") complexos"
done

# --- Etapa 2: Gerar features para cada split ---
echo ""
echo ">>> ETAPA 2: Gerando features (isso pode demorar horas)..."

for SPLIT in train_${MODE} val_${MODE} test; do
    DAT="${OUTPUT_DIR}/complexes_${SPLIT}.dat"
    OUT="${OUTPUT_DIR}/features_${SPLIT}.csv"
    
    if [ -f "$OUT" ]; then
        echo "  ${SPLIT}: features já existem, pulando. Delete ${OUT} para regenerar."
        continue
    fi
    
    echo "  Processando ${SPLIT}..."
    python generate_features.py \
        -inp "${DAT}" \
        -out "${OUT}" \
        -lig "${LIG_CODE}"
    
    # Move logs para a pasta de saída
    [ -f warnings.log ] && mv warnings.log "${OUTPUT_DIR}/warnings_${SPLIT}.log" 2>/dev/null || true
    [ -f errored_complexes.log ] && mv errored_complexes.log "${OUTPUT_DIR}/errored_features_${SPLIT}.log" 2>/dev/null || true
done

# --- Etapa 3: Juntar features com labels ---
echo ""
echo ">>> ETAPA 3: Juntando features com labels (pKa)..."

python merge_features_labels.py \
    --features_train "${OUTPUT_DIR}/features_train_${MODE}.csv" \
    --features_val "${OUTPUT_DIR}/features_val_${MODE}.csv" \
    --features_test "${OUTPUT_DIR}/features_test.csv" \
    --labels "${OUTPUT_DIR}/labels_${MODE}.csv" \
    --output_dir "${OUTPUT_DIR}"

echo ""
echo "============================================================"
echo "  PIPELINE CONCLUÍDO!"
echo "============================================================"
echo ""
echo "  Arquivos prontos para treino:"
echo "    ${OUTPUT_DIR}/train.csv"
echo "    ${OUTPUT_DIR}/val.csv"
echo "    ${OUTPUT_DIR}/test.csv"
echo ""
echo "  Para treinar:"
echo "    python train.py \\"
echo "        -fn_train ${OUTPUT_DIR}/train.csv \\"
echo "        -fn_validate ${OUTPUT_DIR}/val.csv \\"
echo "        -fn_test ${OUTPUT_DIR}/test.csv \\"
echo "        -y_col pKa \\"
echo "        -epochs 100 \\"
echo "        -batch 128"
echo ""
