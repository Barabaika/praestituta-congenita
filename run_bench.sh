# exp='dima_cosmos_300k_tune_1000gen'
# for chain in heavy light; do
#   python -m chain_condition_benchmark \
#     --reference-csv praestituta-congenita_benchmark_100seqs.csv \
#     --query-csv results/${exp}/generated_pairs_${chain}.csv \
#     --n-generations 100 \
#     --target-chain ${chain} \
#     --out-dir results/${exp}/${chain}_out \
#     --config configs/default.json \
#     --summary-aggregation mean \
#     --long-seq-col ${chain}_seq_generated
# done

# chain="heavy"
# for chain in heavy light; do
#   for test in RFP; do
#     python -m chain_condition_benchmark \
#       --reference-csv praestituta-congenita_benchmark_100seqs.csv \
#       --query-csv results/praestituta-congenita_benchmark_100seqs_${test}_${chain}_100x.csv \
#       --n-generations 100 \
#       --target-chain ${chain} \
#       --out-dir results/final_${test}/${chain}_out \
#       --config configs/default.json \
#       --summary-aggregation mean \
#       --long-seq-col gen_seq
#   done
# done

# exp="pabt5_chain_condition_benchmark_100seqs"
# for chain in heavy light; do
#   python -m chain_condition_benchmark \
#     --reference-csv praestituta-congenita_benchmark_100seqs.csv \
#     --query-csv results/${exp}/pabt5_${chain}/query_long.csv \
#     --n-generations 100 \
#     --target-chain ${chain} \
#     --out-dir results/${exp}/${chain}_out \
#     --config configs/default.json \
#     --summary-aggregation mean \
#     --long-seq-col gen_seq
# done


# for chain in light; do
#   for test in TP FP; do
#     python -m chain_condition_benchmark \
#       --reference-csv praestituta-congenita_benchmark_100seqs.csv \
#       --query-csv results/praestituta-congenita_benchmark_100seqs_${test}_${chain}_100x.csv \
#       --n-generations 100 \
#       --target-chain ${chain} \
#       --out-dir results/with_ltype_${test}/${chain}_out \
#       --config configs/only_immuno.json \
#       --summary-aggregation mean \
#       --long-seq-col gen_seq \
#       --add-light-type
#   done
# done


# # ######### BENCH V2
# for chain in heavy light; do
#   for exp in TP; do
#     python -m chain_condition_benchmark \
#       --reference-csv pc_bench_2.csv \
#       --query-csv results/pc_bench_v2/${exp}/${exp}_${chain}.csv \
#       --n-generations 100 \
#       --target-chain ${chain} \
#       --out-dir results/pc_bench_v2_ppl/${exp}/${chain}_out \
#       --config configs/default.json \
#       --summary-aggregation mean \
#       --long-seq-col gen_seq \
#       --immunomatch-fp-csv results/pc_bench_v2/FP/FP_${chain}.csv
#   done
# done


# # # exp='dima_cosmos_300k_tune_1000gen'
# exp='piggen'

# for chain in heavy light; do  
#   python -m chain_condition_benchmark \
#     --reference-csv pc_bench_2.csv \
#     --query-csv results/pc_bench_v2/piggen_chain_condition_benchmark_100seqs/piggen_${chain}/query_long.csv \
#     --n-generations 100 \
#     --target-chain ${chain} \
#     --out-dir results/pc_bench_v2_fid/${exp}/${chain}_out \
#     --config configs/only_fid.json \
#     --summary-aggregation mean \
#     --long-seq-col gen_seq \
#     --immunomatch-fp-csv results/pc_bench_v2/FP/FP_${chain}.csv
# done

    # --long-seq-col ${chain}_seq_generated \
    # --query-csv results/pc_bench_v2/${exp}/pc2_generated_pairs_${chain}.csv \

# exp='dima_cosmos_300k_tune_1000gen'
# for chain in heavy light; do  
#   python -m chain_condition_benchmark \
#     --reference-csv pc_bench_2.csv \
#     --query-csv results/pc_bench_v2/${exp}/pc2_generated_pairs_${chain}.csv \
#     --n-generations 100 \
#     --target-chain ${chain} \
#     --out-dir results/pc_bench_v2_fid/${exp}/${chain}_out \
#     --config configs/only_fid.json \
#     --summary-aggregation mean \
#     --long-seq-col ${chain}_seq_generated \
#     --immunomatch-fp-csv results/pc_bench_v2/FP/FP_${chain}.csv
# done


# ######### BENCH V3
# for chain in heavy light; do
#   for exp in FP TP; do
#     python -m chain_condition_benchmark \
#       --reference-csv pc_bench_from_dima_test.csv \
#       --query-csv results/pc_bench_from_dima_test/pc_bench_from_dima_test_${exp}_${chain}_100x.csv \
#       --n-generations 100 \
#       --target-chain ${chain} \
#       --out-dir results/pc_bench_from_dima_test/${exp}/${chain}_out \
#       --config configs/default.json \
#       --summary-aggregation mean \
#       --long-seq-col gen_seq \
#       --immunomatch-fp-csv results/pc_bench_from_dima_test/FP/${chain}_out/per_generation.csv
#   done
# done

# exp='piggen'
# for chain in heavy light; do  
#   python -m chain_condition_benchmark \
#     --reference-csv pc_bench_from_dima_test.csv \
#     --query-csv results/pc_bench_from_dima_test/${exp}/piggen_${chain}/query_long.csv \
#     --n-generations 100 \
#     --target-chain ${chain} \
#     --out-dir results/pc_bench_from_dima_test/${exp}/${chain}_out \
#     --config configs/default.json \
#     --summary-aggregation mean \
#     --long-seq-col gen_seq \
#     --immunomatch-fp-csv results/pc_bench_from_dima_test/FP/${chain}_out/per_generation.csv
# done

exp='dima_esm3_crossattn_condenc'
for chain in heavy light; do  
  python -m chain_condition_benchmark \
    --reference-csv pc_bench_from_dima_test.csv \
    --query-csv results/pc_bench_from_dima_test/${exp}/${exp}_${chain}.csv \
    --n-generations 100 \
    --target-chain ${chain} \
    --out-dir results/pc_bench_from_dima_test/${exp}/${chain}_out \
    --config configs/default.json \
    --summary-aggregation mean \
    --long-seq-col ${chain}_seq_generated \
    --immunomatch-fp-csv results/pc_bench_from_dima_test/FP/${chain}_out/per_generation.csv
done

