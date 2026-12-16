"""Run a single stage or the entire workflow."""
import os,sys,runpy
from pathlib import Path
code=Path(__file__).resolve().parent
root=code.parent
os.chdir(root)
sys.path.insert(0,str(code))
sys.dont_write_bytecode=True
os.environ['MPLBACKEND']='Agg'
os.environ['MPLCONFIGDIR']=str(root/'output'/'mpl')
stages=['prepare','continuous','line_effects','state','state_figures','descriptive','overview','plots']
for name in sys.argv[1:] or stages:
    if name not in stages:raise ValueError(name)
    print('Running',name,flush=True)
    runpy.run_path(str(code/(name+'.py')),run_name='__main__')
