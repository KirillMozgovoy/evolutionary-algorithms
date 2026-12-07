from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parent
out=root/"results";out.mkdir(exist_ok=True)
with (out/"solver.log").open("w",encoding="utf-8") as log:
    subprocess.run([sys.executable,"-u",str(root/"main.py")],stdout=log,stderr=subprocess.STDOUT,check=True)
print(f"Results written to {out}")
