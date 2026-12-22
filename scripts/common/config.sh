# Per-dataset settings of the paper experiments, shared by the job scripts in scripts/run/ (source this file, then call cfg <key>).
# Sets: D (dataset dir name), M (metric), H (HNSW-PF index), CGKL (cgk_lsh truncation lengths: 0 = average
# length, and 2x the average length), CLS (the test query set: query_test_<CLS>.txt, see scripts/data/prepare_queries.sh),
# VCLS (the validation query set, query_val_<VCLS>.txt; CLS unless set: SIFT and GIST have official query vectors
# for the test queries only), OPS (the edit-operation query sets of Section 5.3), TAU (selected tau),
# T, ELL, RHO (preloading ratio rho of the candidate-first order, 0 = off), S (additional start vertices, 0 = portals
# only): the final configuration used in the paper.
# Baseline settings of the main comparison: ACG (ACORN-gamma variant chosen on validation queries, report/acorn.py),
# PGT (pgvector test grid ef_search x max_scan_tuples, chosen on validation queries, report/pgvector.py), and
# MQS (methods run on the first n test queries because one run would exceed three hours: "<part>:<n> ...").
# BIN: directory of the binaries (editann_bench, generate_groundtruth, pgvector_bench), EDITANN_BIN or exp/build.
BIN=${EDITANN_BIN:-exp/build}
cfg() {
  VCLS=; OPS="opins opdel opsub opmix"
  case $1 in
  ssh)        D=loghub_ssh_dn600k;  M=cosine; H=result/index/loghub_ssh_dn600k_hnsw_M16_efc200.bin; CGKL="0 152"
              CLS=noise;                        TAU=2;  T=3;  ELL=9;  RHO=32;  S=64
              ACG=256; MQS=""
              PGT=10x1000,20x1000,40x1000,100x1000,200x1000,400x1000,40x3000,10x10000,20x10000,100x10000,200x10000,400x10000,100x100000,200x100000,400x100000,40x300000,400x1000000 ;;
  bgl)        D=loghub_bgl_dn1m;    M=cosine; H=result/index/loghub_bgl_dn1m_hnsw_M16_efc200.bin; CGKL="0 118"
              CLS=heldout;                      TAU=1;  T=2;  ELL=6;  RHO=32;  S=64
              ACG=256; MQS=""
              PGT=10x1000,40x1000,100x1000,200x1000,40x3000,40x10000,200x10000,40x30000,40x100000,100x100000,40x300000,40x1000000 ;;
  proteingym) D=proteingym;         M=cosine; H=result/index/proteingym_hnsw_M16_efc200.bin; CGKL="0 868"
              CLS=noise_reembed;                TAU=2;  T=4;  ELL=8;  RHO=16;  S=0
              ACG=80; MQS=""
              PGT=10x1000,40x1000,200x1000,400x1000,40x3000,20x10000,40x10000,400x10000,40x30000,40x100000,100x100000,400x100000 ;;
  uniprot)    D=uniparc_ecoli_1m;   M=cosine; H=result/index/uniparc_ecoli_1m_hnsw_M16_efc200.bin; CGKL="0 810"
              CLS=noise;                        TAU=10; T=10; ELL=9;  RHO=64;  S=0
              ACG=80; MQS=""
              PGT=10x1000,20x1000,200x1000,40x3000,40x10000,100x10000,200x10000,40x30000,40x100000,200x100000 ;;
  oas)        D=oas_turner_1m;      M=cosine; H=result/index/oas_turner_1m_hnsw_M16_efc200.bin; CGKL="0 736"
              CLS=noise_reembed;                TAU=6;  T=8;  ELL=12; RHO=0;   S=0
              ACG=80; MQS="cgk:300 acorn:300"
              PGT=20x1000,40x1000,100x1000,200x1000,400x1000,40x10000,100x10000,200x10000 ;;
  gg2)        D=gg2_v4l150_1m;      M=cosine; H=result/index/gg2_v4l150_1m_hnsw_M16_efc200.bin; CGKL="0 300"
              CLS=noise_reembed;                TAU=10; T=11; ELL=10; RHO=0;   S=0
              ACG=256; MQS="cgk:300 mh:300 pg:300 acorn:100"
              PGT=10x1000,20x1000,40x1000,100x1000,200x1000,40x3000,10x10000,40x10000,100x10000,20x100000,40x100000,100x100000,40x1000000 ;;
  sift)       D=sift1m_bgl_random;  M=l2;     H=result/index/sift_hnsw_M16_efc200.bin; CGKL="0 98"
              CLS=heldout_vector;               TAU=2;  T=3;  ELL=4;  RHO=128; S=64
              VCLS=heldout_string; OPS="ophvins ophvdel ophvsub ophvmix"
              ACG=80; MQS=""
              PGT=40x1000,40x3000,10x10000,20x10000,40x10000,200x10000,40x30000,20x100000,40x100000,200x100000,40x300000,20x1000000,100x1000000,200x1000000 ;;
  gist)       D=gist1m_bgl_random;  M=l2;     H=result/index/gist_hnsw_M16_efc200.bin; CGKL="0 98"
              CLS=heldout_vector;               TAU=3;  T=4;  ELL=4;  RHO=128; S=64
              VCLS=heldout_string
              ACG=256; MQS=""
              PGT=40x1000,40x3000,10x10000,20x10000,40x10000,100x10000,200x10000,400x10000,40x30000,10x100000,20x100000,100x100000,400x100000,40x1000000,100x1000000,200x1000000,400x1000000 ;;
  *) echo "unknown key $1" >&2; return 1 ;;
  esac
  VCLS=${VCLS:-$CLS}
  IDX=result/index/editann/${D}_T${T}_ell${ELL}_R20_certs1_knnhnsw.idx
}
# mq <part>: number of test queries of a method in the main comparison (1000 unless listed in MQS)
mq() {
  local e
  for e in $MQS; do [ "${e%%:*}" = "$1" ] && { echo "${e#*:}"; return; }; done
  echo 1000
}
