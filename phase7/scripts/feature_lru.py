"""Exact-key bounded LRU. No model/GPU/GT/data loading or future prefetch API."""
from collections import OrderedDict
import hashlib

def cache_key(context_digest,rgb_shape,rgb_bytes):
    """No query index, GT pose, heading or future request information enters the key."""
    return hashlib.sha256(context_digest.encode()+str(tuple(rgb_shape)).encode()+rgb_bytes).hexdigest()

class FeatureLRU:
    def __init__(self,capacity,max_bytes):
        if capacity<1 or max_bytes<1:raise ValueError('Cache must be positively bounded')
        self.capacity,self.max_bytes=capacity,max_bytes
        self.entries=OrderedDict();self.payload_bytes=0;self.evictions=0
        self.peak_payload_bytes=0;self.peak_entries=0

    def get(self,key):
        if key not in self.entries:return None
        value,size=self.entries[key];self.entries.move_to_end(key);return value

    def put(self,key,value,size):
        if size<0:raise ValueError('Negative payload')
        if key in self.entries:
            _,old=self.entries.pop(key);self.payload_bytes-=old
        if size>self.max_bytes:return False
        while self.entries and (len(self.entries)>=self.capacity or self.payload_bytes+size>self.max_bytes):
            _,(_,old)=self.entries.popitem(last=False);self.payload_bytes-=old;self.evictions+=1
        self.entries[key]=(value,size);self.payload_bytes+=size
        self.peak_payload_bytes=max(self.peak_payload_bytes,self.payload_bytes)
        self.peak_entries=max(self.peak_entries,len(self.entries));return True

    def clear(self):
        self.entries.clear();self.payload_bytes=0

    def __len__(self):return len(self.entries)
