"""Reproduce CPU studies in a fresh run folder; input data stay private."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse,shutil,subprocess,sys
from pathlib import Path
from restore_inputs import restore
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--raw-dir',type=Path,required=True)
    p.add_argument('--bilstm',type=Path,required=True,help='recovery/best.npz from the earlier CPU checkpoint archive')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    code=Path(__file__).resolve().parent
    base=code.parent
    root=a.output/'project'
    root.mkdir(parents=True,exist_ok=True)
    shutil.copytree(base/'metadata/outputs',root/'outputs',dirs_exist_ok=True)
    restore(root,a.raw_dir)
    def run(script,*args):subprocess.run([sys.executable,str(code/script),*map(str,args)],check=True)
    run('graph_study.py',root,base/'metadata/ViGoEmotions_3Seeds_Results.zip',a.output/'graph')
    run('validation_review.py',a.output/'graph/predictions/target_ensemble_validation.npz',a.output/'graph')
    run('joint_cpu.py',root,a.output/'joint')
    run('noise.py',root,a.bilstm,base/'results/prior/rq1',a.output/'rq4')
if __name__=='__main__':main()
