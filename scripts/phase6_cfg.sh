# Per-dataset settings of the paper experiments, shared by the scripts/phase6_* job scripts (source this file, then call cfg <key>).
# Sets: D (dataset dir name), M (metric), H (HNSW-PF index), CGKL (cgk_lsh truncation lengths: 0 = average
# length, and 2x the average length), CLS (the two query classes: selected class first), TAU (selected tau),
# T, ELL, R (count seeding, 0 = off), S (global entry, 0 = portal start): the final configuration used in the paper.
cfg() {
  case $1 in
  ssh)        D=loghub_ssh_dn600k;  M=cosine; H=result/index/loghub_ssh_dn600k_hnsw_M16_efc200.bin; CGKL="0 152"
              CLS="noise heldout";              TAU=2;  T=3;  ELL=9;  R=32;  S=64 ;;
  bgl)        D=loghub_bgl_dn1m;    M=cosine; H=result/index/loghub_bgl_dn1m_hnsw_M16_efc200.bin; CGKL="0 118"
              CLS="heldout noise";              TAU=1;  T=2;  ELL=6;  R=32;  S=64 ;;
  proteingym) D=proteingym;         M=cosine; H=result/index/proteingym_hnsw_M16_efc200.bin; CGKL="0 868"
              CLS="noise_reembed heldout";      TAU=2;  T=4;  ELL=8;  R=16;  S=0 ;;
  uniprot)    D=uniparc_ecoli_1m;   M=cosine; H=result/index/uniparc_ecoli_1m_hnsw_M16_efc200.bin; CGKL="0 810"
              CLS="noise heldout";              TAU=10; T=10; ELL=9;  R=64;  S=0 ;;
  oas)        D=oas_turner_1m;      M=cosine; H=result/index/oas_turner_1m_hnsw_M16_efc200.bin; CGKL="0 736"
              CLS="noise_reembed heldout";      TAU=6;  T=8;  ELL=12; R=0;   S=0 ;;
  gg2)        D=gg2_v4l150_1m;      M=cosine; H=result/index/gg2_v4l150_1m_hnsw_M16_efc200.bin; CGKL="0 300"
              CLS="noise_reembed heldout";      TAU=10; T=11; ELL=10; R=0;   S=0 ;;
  sift)       D=sift1m_bgl_random;  M=l2;     H=result/index/sift_hnsw_M16_efc200.bin; CGKL="0 98"
              CLS="heldout_string noise";       TAU=2;  T=3;  ELL=4;  R=128; S=64 ;;
  gist)       D=gist1m_bgl_random;  M=l2;     H=result/index/gist_hnsw_M16_efc200.bin; CGKL="0 98"
              CLS="heldout_string noise";       TAU=3;  T=4;  ELL=4;  R=128; S=64 ;;
  ssh100k)    D=loghub_ssh_dn100k;  M=cosine; H=-; CGKL=0  # small dataset for the pgvector correctness check only
              CLS="noise heldout";              TAU=2;  T=3;  ELL=5;  R=0;   S=0 ;;
  *) echo "unknown key $1" >&2; return 1 ;;
  esac
  IDX=result/index/editann/${D}_T${T}_ell${ELL}_R20_certs1_knnhnsw.idx
}
