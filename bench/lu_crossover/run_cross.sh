#!/bin/bash
# LU crossover benchmark: P concurrent processes (72/P threads each, own cores), MPS on.
# Usage: run_cross.sh <z|d> <P> <NMAX>   -> cross.<prec>.P<P>.out (mean time over processes per n and path)
prec=$1; P=$2; NMAX=$3; T=$((72/P)); H=$(cd $(dirname $0); pwd)
NV25=/home1/apps/nvidia/Linux_aarch64/25.3; NV26=/home1/apps/nvidia/Linux_aarch64/26.1
export LD_LIBRARY_PATH=$NV25/compilers/lib:$NV26/cuda/13.1/targets/sbsa-linux/lib
SO=${SO:-$H/../../scilib-dbi.so}
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps-pipe-$USER-$$ CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log-$USER-$$
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY; nvidia-cuda-mps-control -d
trap 'echo quit | nvidia-cuda-mps-control; rm -rf $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY' EXIT
W=$H/cross.$prec.P$P; rm -rf $W; mkdir -p $W
for path in cpu hybrid cusolver; do
  case $path in cpu) PRE=;; hybrid) PRE=$SO; M=1;; cusolver) PRE=$SO; M=0;; esac
  for r in $(seq 0 $((P-1))); do
    env OMP_NUM_THREADS=$T OMP_PROC_BIND=close NMAX=$NMAX SCILIB_MATRIX_OFFLOAD_SIZE=1 SCILIB_GETRF_MODE=$M ${PRE:+LD_PRELOAD=$PRE} \
      numactl -C $((r*T))-$((r*T+T-1)) -m 0 $H/lubench $prec $path > $W/$path.$r 2>/dev/null &
  done; wait
done
cat $W/*.* | awk '{split($3,a,"="); k=$2" "a[2]; s[k]+=$4; c[k]++} END{for(k in s) print k, s[k]/c[k]}' | sort -k2n -k1 > $H/cross.$prec.P$P.out
