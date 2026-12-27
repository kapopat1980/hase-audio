import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import glob,json; from evaluate import one; from multiprocessing import Pool
if __name__=='__main__':
    F=sorted(glob.glob('f/*_[45][04]_*.npz'))
    with Pool(2) as p: R=p.map(one,F,chunksize=1)
    json.dump(R,open('res_stc.json','w')); print(len(R))
