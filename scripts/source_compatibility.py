"""Validate one documented fastpath-only fix; reject any change to reference execution."""
import ast
import hashlib
import json
from benchmark import ROOT,sha

def reference_ast(text):
    tree=ast.parse(text)
    expected=ast.dump(ast.parse('self.a.fastpath',mode='eval').body)
    found=0
    for node in ast.walk(tree):
        if isinstance(node,ast.If) and ast.dump(node.test)==expected:
            node.body=[ast.Pass()];found+=1
    if found!=1:raise ValueError('Expected exactly one isolated fastpath branch')
    return ast.dump(tree,include_attributes=False)

def compatible_sources(left,right):
    if left==right:return True
    key=str(ROOT/'scripts/benchmark.py')
    if left.keys()!=right.keys() or [k for k in left if left[k]!=right[k]]!=[key]:return False
    record_path=ROOT/'analysis/fastpath_only_revision.json'
    if not record_path.is_file():return False
    record=json.loads(record_path.read_text())
    old=ROOT/'analysis/benchmark_before_fastpath_fix.py.txt';current=ROOT/'scripts/benchmark.py'
    if {left[key],right[key]}!={record['old_sha256'],record['new_sha256']}:return False
    if sha(old)!=record['old_sha256'] or sha(current)!=record['new_sha256']:return False
    a,b=reference_ast(old.read_text()),reference_ast(current.read_text())
    return a==b and hashlib.sha256(a.encode()).hexdigest()==record['reference_ast_sha256']
