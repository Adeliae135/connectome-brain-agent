"""Bounded genuine MPS full-learning horizon1024, chunks256 vs512."""
import argparse
from pathlib import Path
import torch
from evaluation.native_metal_combined_scale import init_report,measure_case,planning,expected_calls
from evaluation.native_cuda_scaled_shard import write_report
N=32768
STEPS=1024
CHUNKS=(256,512)
CASE="long-32k-1024"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse to overwrite evidence")
    torch.set_num_threads(2)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    r=init_report(CASE,N,STEPS,CHUNKS)
    r["limitations"].append("32K circuit is not the prior 65K size; do not compare rates as a causal optimization.")
    measure_case(N,STEPS,CHUNKS,r,lambda:write_report(a.output,r))

if __name__=="__main__":main()
