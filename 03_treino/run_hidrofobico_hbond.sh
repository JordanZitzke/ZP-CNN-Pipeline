#!/bin/bash
# ===========================================================================
# run_hidrofobico_hbond.sh — 10 treinamentos de um modelo de 2 canais
#   (Modelo Hidrofóbico: ch1 + ch2 | Modelo Hbond: ch1 + ch3)
#
# Uso:
#   chmod +x run_hidrofobico_hbond.sh
#   ./run_hidrofobico_hbond.sh hidrofobico
#   ./run_hidrofobico_hbond.sh hbond
#
# Estrutura de saída:
#   resultados_2ch/
#   ├── 1/
#   │   ├── model_2channel.h5
#   │   ├── scaler_2channel.pkl
#   │   ├── training_log_2ch.csv
#   │   └── terminal_output.txt
#   ├── 2/
#   │   └── ...
#   ...
#   └── resumo.csv
# ===========================================================================

# ===== CONFIGURAÇÃO =====
MODELO="$1"
case "$MODELO" in
    hidrofobico) PREFIXO="2ch" ;;        # CSVs gerados por merge_channels.py
    hbond)       PREFIXO="2ch_hbond" ;;  # CSVs gerados por prepare_2ch_hbond.py
    *) echo "Uso: $0 hidrofobico|hbond"; exit 1 ;;
esac
SCRIPT="train_2channel.py"
# >>> ALTERE: pasta com os CSVs de 2 canais gerados em 02_canais_plip/
DATA_DIR="${DATA_DIR:-/caminho/para/dados_2ch}"
# >>> ALTERE: pasta onde as 10 execuções (modelo, scaler e log de cada uma) serão salvas
OUT_DIR="${OUT_DIR:-./resultados_${MODELO}}"
N_RUNS=10
MAX_RETRIES=5  # máximo de tentativas por run (caso NaN impeça modelo de salvar)

# Hiperparâmetros
ALPHA=0.8
DROPOUT=0.0
LR=0.001
EPOCHS=300
BATCH=128
PATIENCE=40

# CSVs
TRAIN_CSV="$DATA_DIR/train_${PREFIXO}.csv"
VAL_CSV="$DATA_DIR/val_${PREFIXO}.csv"
TEST_CSV="$DATA_DIR/test_${PREFIXO}.csv"

# ===========================================================================

echo "======================================================================"
echo "  BATCH TRAINING — $N_RUNS treinamentos do OnionNet 2ch"
echo "======================================================================"
echo "  Script:  $SCRIPT"
echo "  Dados:   $DATA_DIR"
echo "  Saída:   $OUT_DIR"
echo "  α=$ALPHA  lr=$LR  dropout=$DROPOUT  epochs=$EPOCHS"
echo "======================================================================"
echo ""

# Verifica arquivos
for f in "$SCRIPT" "$TRAIN_CSV" "$VAL_CSV" "$TEST_CSV"; do
    if [ ! -f "$f" ]; then
        echo "ERRO: Arquivo não encontrado: $f"
        exit 1
    fi
done

mkdir -p "$OUT_DIR"

# Arquivo de resumo
RESUMO="$OUT_DIR/resumo.csv"
echo "run,epoch_salvo,pcc_val,pcc_test,rmse_test,loss_val,tentativas,tempo_min" > "$RESUMO"

TOTAL_START=$(date +%s)
SUCESSO=0
FALHA=0

for RUN in $(seq 1 $N_RUNS); do
    echo ""
    echo "======================================================================"
    echo "  RUN $RUN/$N_RUNS"
    echo "======================================================================"

    RUN_DIR="$OUT_DIR/$RUN"
    mkdir -p "$RUN_DIR"

    TENTATIVA=0
    RUN_OK=false

    while [ $TENTATIVA -lt $MAX_RETRIES ] && [ "$RUN_OK" = false ]; do
        TENTATIVA=$((TENTATIVA + 1))
        echo "  Tentativa $TENTATIVA/$MAX_RETRIES..."

        RUN_START=$(date +%s)

        python "$SCRIPT" \
            -fn_train "$TRAIN_CSV" \
            -fn_validate "$VAL_CSV" \
            -fn_test "$TEST_CSV" \
            -y_col pKa \
            -model "$RUN_DIR/model_2channel.h5" \
            -scaler "$RUN_DIR/scaler_2channel.pkl" \
            -log "$RUN_DIR/training_log_2ch.csv" \
            -terminal_log "$RUN_DIR/terminal_output.txt" \
            -alpha $ALPHA \
            -dropout $DROPOUT \
            -lr_init $LR \
            -epochs $EPOCHS \
            -batch $BATCH \
            -patience $PATIENCE

        EXIT_CODE=$?
        RUN_END=$(date +%s)
        RUN_TIME=$(( (RUN_END - RUN_START) / 60 ))

        # Verifica se o modelo foi salvo E o log tem dados válidos
        if [ $EXIT_CODE -eq 0 ] && [ -f "$RUN_DIR/model_2channel.h5" ] && [ -f "$RUN_DIR/training_log_2ch.csv" ]; then
            # Extrai métricas do melhor modelo via o log CSV
            METRICS=$(python3 -c "
import pandas as pd
log = pd.read_csv('$RUN_DIR/training_log_2ch.csv')
# Reconstrói early stopping
best_loss, best_ep = 999.9, 0
for _, r in log.iterrows():
    if best_loss - r['loss_val'] >= 0.01:
        best_loss = r['loss_val']
        best_ep = int(r['epoch'])
if best_ep > 0:
    s = log[log['epoch']==best_ep].iloc[0]
    print(f\"{best_ep},{s['pcc_val']:.4f},{s['pcc_test']:.4f},{s['rmse_test']:.4f},{s['loss_val']:.4f}\")
else:
    print('FAIL')
" 2>/dev/null)

            if [ "$METRICS" != "FAIL" ] && [ -n "$METRICS" ]; then
                echo "$RUN,$METRICS,$TENTATIVA,$RUN_TIME" >> "$RESUMO"
                RUN_OK=true
                SUCESSO=$((SUCESSO + 1))
                echo "  ✓ Run $RUN concluído (tentativa $TENTATIVA, ${RUN_TIME}min)"
                echo "    Métricas: $METRICS"
            else
                echo "  ✗ Log sem dados válidos, retentando..."
                rm -f "$RUN_DIR/model_2channel.h5"  # força retry limpo
            fi
        else
            echo "  ✗ Treinamento falhou (exit=$EXIT_CODE), retentando..."
            rm -f "$RUN_DIR/model_2channel.h5"
        fi
    done

    if [ "$RUN_OK" = false ]; then
        echo "  ✗✗ Run $RUN FALHOU após $MAX_RETRIES tentativas!"
        echo "$RUN,FAIL,FAIL,FAIL,FAIL,FAIL,$MAX_RETRIES,$RUN_TIME" >> "$RESUMO"
        FALHA=$((FALHA + 1))
    fi
done

TOTAL_END=$(date +%s)
TOTAL_TIME=$(( (TOTAL_END - TOTAL_START) / 60 ))

echo ""
echo "======================================================================"
echo "  RESUMO FINAL"
echo "======================================================================"
echo "  Sucessos: $SUCESSO/$N_RUNS"
echo "  Falhas:   $FALHA/$N_RUNS"
echo "  Tempo total: ${TOTAL_TIME} min"
echo "  Resumo CSV: $RESUMO"
echo "======================================================================"

# Estatísticas
if [ $SUCESSO -gt 0 ]; then
    echo ""
    python3 -c "
import pandas as pd
df = pd.read_csv('$RESUMO')
df = df[df['pcc_test'] != 'FAIL']
df['pcc_test'] = df['pcc_test'].astype(float)
df['rmse_test'] = df['rmse_test'].astype(float)
df['pcc_val'] = df['pcc_val'].astype(float)
print('  ESTATÍSTICAS (${SUCESSO} runs válidos):')
print(f'    PCC test:  {df[\"pcc_test\"].mean():.4f} ± {df[\"pcc_test\"].std():.4f}  (min={df[\"pcc_test\"].min():.4f}, max={df[\"pcc_test\"].max():.4f})')
print(f'    RMSE test: {df[\"rmse_test\"].mean():.4f} ± {df[\"rmse_test\"].std():.4f}  (min={df[\"rmse_test\"].min():.4f}, max={df[\"rmse_test\"].max():.4f})')
print(f'    PCC val:   {df[\"pcc_val\"].mean():.4f} ± {df[\"pcc_val\"].std():.4f}')
print(f'    Epoch médio: {df[\"epoch_salvo\"].mean():.0f} ± {df[\"epoch_salvo\"].std():.0f}')
"
fi
