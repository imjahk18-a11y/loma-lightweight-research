"""CPU correctness tests of cache invalidation, causality, memory bounds and held-out protection."""
import inspect
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from feature_lru import FeatureLRU,cache_key
from map_reuse import lru_trace
ROOT=Path(__file__).resolve().parents[2]

class CacheTests(unittest.TestCase):
    def test_actual_lru_recency_and_eviction(self):
        cache=FeatureLRU(2,100);hit=[]
        for key in ['a','b','a','c','b']:
            value=cache.get(key);hit.append(value is not None)
            if value is None:cache.put(key,key,20)
        self.assertEqual(hit,[False,False,True,False,False])
        self.assertEqual(cache.evictions,2)
        self.assertLessEqual(cache.peak_entries,2)

    def test_payload_budget_and_oversized_entry(self):
        cache=FeatureLRU(10,80)
        self.assertTrue(cache.put('a','a',50));self.assertTrue(cache.put('b','b',50))
        self.assertIsNone(cache.get('a'));self.assertEqual(cache.payload_bytes,50)
        self.assertFalse(cache.put('too_big','x',81));self.assertEqual(cache.payload_bytes,50)
        cache.clear();self.assertEqual(cache.payload_bytes,0);self.assertEqual(len(cache),0)

    def test_key_invalidates_precision_shape_or_pixels(self):
        one=cache_key('checkpoint/float16',(2,2,3),b'pixels')
        self.assertNotEqual(one,cache_key('checkpoint/bfloat16',(2,2,3),b'pixels'))
        self.assertNotEqual(one,cache_key('checkpoint/float16',(3,2,3),b'pixels'))
        self.assertNotEqual(one,cache_key('checkpoint/float16',(2,2,3),b'new'))
        self.assertEqual(one,cache_key('checkpoint/float16',(2,2,3),b'pixels'))
        self.assertEqual(list(inspect.signature(cache_key).parameters),['context_digest','rgb_shape','rgb_bytes'])

    def test_real_development_queries_are_causal_not_prefilled(self):
        import csv
        with (ROOT/'phase7/analysis/map_identity_manifest.csv').open() as f:rows=list(csv.DictReader(f))[:100]
        trace=lru_trace([r['map_pixel_sha256'] for r in rows],64)
        self.assertFalse(trace[0]['cache_hit'])
        self.assertEqual(sum(t['cache_hit'] for t in trace),15)
        seen=set()
        for row,t in zip(rows,trace):
            if t['cache_hit']:self.assertIn(row['map_pixel_sha256'],seen)
            seen.add(row['map_pixel_sha256'])

    def test_cache_runner_rejects_final_range(self):
        import cache_benchmark
        with patch.object(sys,'argv',['cache_benchmark','--dtype','fp16','--mode','online','--out','/tmp/not-created-cache-test','--n','900']):
            with self.assertRaises(SystemExit):cache_benchmark.parse()

    def test_original_frozen_files_are_unchanged(self):
        sys.path.insert(0,str(ROOT/'scripts'))
        from benchmark import source_identity
        freeze=json.loads((ROOT/'analysis/phase6_freeze.json').read_text())
        self.assertEqual(freeze['source_hashes'],source_identity())

if __name__=='__main__':unittest.main(verbosity=2)
