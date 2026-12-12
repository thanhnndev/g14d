#!/usr/bin/env python3
import sys, collections
# List op types (with counts) in ONNX files. Stdlib only: a minimal protobuf walk, no `onnx` package.
# Usage: python3 -I bench/mic/onnx_ops.py model.onnx ...
def fields(b):
    i=0
    while i<len(b):
        k=0;s=0
        while True:
            c=b[i];i+=1;k|=(c&0x7f)<<s;s+=7
            if c<0x80:break
        f,w=k>>3,k&7
        if w==0:
            while b[i]&0x80:i+=1
            i+=1;yield f,w,None
        elif w==1:i+=8;yield f,w,None
        elif w==5:i+=4;yield f,w,None
        elif w==2:
            n=0;s=0
            while True:
                c=b[i];i+=1;n|=(c&0x7f)<<s;s+=7
                if c<0x80:break
            yield f,w,b[i:i+n];i+=n
        else: raise ValueError(w)
def graph_ops(g,cnt):
    for f,w,v in fields(g):
        if f==1 and v is not None:  # node
            op=None
            for nf,nw,nv in fields(v):
                if nf==4: op=nv.decode()
                if nf==5 and nv is not None:  # attribute -> subgraphs (g=6, graphs=11)
                    for af,aw,av in fields(nv):
                        if af==6 and av is not None: graph_ops(av,cnt)
            cnt[op]+=1
for p in sys.argv[1:]:
    b=open(p,'rb').read(); cnt=collections.Counter(); opset=[]
    for f,w,v in fields(b):
        if f==7: graph_ops(v,cnt)
        if f==8:
            d={ff:vv for ff,ww,vv in fields(v)}
    print(p, dict(cnt.most_common()))
