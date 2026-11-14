"""Fetch the exact official LoMa training source; never vendor model weights."""
import subprocess
from pathlib import Path
r=Path(__file__).resolve().parents[1];p=r/'third_party/LoMa-train'
if p.exists():raise FileExistsError(p)
p.parent.mkdir(exist_ok=True)
subprocess.run(['git','clone','https://github.com/davnords/LoMa.git',str(p)],check=True)
subprocess.run(['git','-C',str(p),'checkout','b865749154ff3047ab7fc9cf9912ae269aa5ef69'],check=True)
