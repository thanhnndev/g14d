#!/usr/bin/env python3
# List the layers of an ONNX model (ops, conv kinds, shapes, MACs) with no dependencies (no onnx / numpy).
# Usage: python3 -I tools/onnx-layers.py model.onnx [-v]
import sys, struct, collections, math
def varint(b,i):
    r=s=0
    while True:
        c=b[i]; i+=1; r|=(c&0x7f)<<s; s+=7
        if c<0x80: return r,i
def fields(b):
    i=0; n=len(b)
    while i<n:
        k,i=varint(b,i); f,t=k>>3,k&7
        if t==0: v,i=varint(b,i)
        elif t==1: v=b[i:i+8]; i+=8
        elif t==2: l,i=varint(b,i); v=b[i:i+l]; i+=l
        elif t==5: v=b[i:i+4]; i+=4
        else: raise ValueError(t)
        yield f,t,v
def packed(v):
    out=[];i=0
    while i<len(v):
        x,i=varint(v,i); out.append(x-(1<<64) if x>=1<<63 else x)
    return out
def sint(x): return x-(1<<64) if x>=1<<63 else x
def attr(b):
    a={'ints':[],'floats':[]}
    for f,t,v in fields(b):
        if f==1: a['name']=v.decode()
        elif f==2: a['f']=struct.unpack('<f',v)[0]
        elif f==3: a['i']=sint(v)
        elif f==4: a['s']=v
        elif f==7: a['floats']+= [struct.unpack('<f',v)[0]] if t==5 else list(struct.unpack('<%df'%(len(v)//4),v))
        elif f==8: a['ints']+= [sint(v)] if t==0 else packed(v)
    return a
def node(b):
    n={'in':[],'out':[],'attr':{},'domain':''}
    for f,t,v in fields(b):
        if f==1: n['in'].append(v.decode())
        elif f==2: n['out'].append(v.decode())
        elif f==3: n['name']=v.decode()
        elif f==4: n['op']=v.decode()
        elif f==5: a=attr(v); n['attr'][a['name']]=a
        elif f==7: n['domain']=v.decode()
    return n
def tensor(b):
    d={'dims':[],'dt':None}
    for f,t,v in fields(b):
        if f==1: d['dims']+= [v] if t==0 else packed(v)
        elif f==2: d['dt']=v
        elif f==8: d['name']=v.decode()
        elif f==9: d['raw']=v
        elif f==4: d.setdefault('fl',[]).extend(struct.unpack('<%df'%(len(v)//4),v) if t==2 else [struct.unpack('<f',v)[0]])
        elif f==7: d.setdefault('i64',[]).extend(packed(v) if t==2 else [sint(v)])
    return d
def vinfo(b):
    name=None; shape=[]; et=None
    for f,t,v in fields(b):
        if f==1: name=v.decode()
        elif f==2:
            for f2,t2,v2 in fields(v):
                if f2==1:
                    for f3,t3,v3 in fields(v2):
                        if f3==1: et=v3
                        if f3==2:
                            for f4,t4,v4 in fields(v3):
                                if f4==1:
                                    dv=None
                                    for f5,t5,v5 in fields(v4):
                                        if f5==1: dv=v5
                                        if f5==2: dv=v5.decode()
                                    shape.append(dv)
    return name,shape,et
m=open(sys.argv[1],'rb').read()
g=None; ops=[]; prod=''
for f,t,v in fields(m):
    if f==7: g=v
    if f==8:
        dom='';ver=0
        for f2,t2,v2 in fields(v):
            if f2==1: dom=v2.decode()
            if f2==2: ver=v2
        ops.append((dom,ver))
    if f==2: prod=v.decode()
    if f==3: prod+=' '+v.decode()
nodes=[];inits={};inputs=[];outputs=[]
for f,t,v in fields(g):
    if f==1: nodes.append(node(v))
    elif f==5: d=tensor(v); inits[d['name']]=d
    elif f==11: inputs.append(vinfo(v))
    elif f==12: outputs.append(vinfo(v))
DT={1:'f32',2:'u8',3:'i8',6:'i32',7:'i64',10:'f16',16:'bf16'}
print('file',sys.argv[1]); print('producer',prod,'opsets',ops)
print('inputs',[i for i in inputs if i[0] not in inits]); print('outputs',outputs)
params=sum(math.prod(d['dims']) if d['dims'] else 1 for d in inits.values())
print('initializers',len(inits),'params',params, collections.Counter(DT.get(d['dt'],d['dt']) for d in inits.values()))
print('op counts',collections.Counter(n['op'] for n in nodes))
# shape propagation
sh={i[0]:[x if isinstance(x,int) else 1 for x in i[1]] for i in inputs if i[0] not in inits}
for k,d in inits.items(): sh[k]=d['dims']
def cval(name):
    d=inits.get(name)
    if not d: return None
    if 'raw' in d:
        if d['dt']==7: return list(struct.unpack('<%dq'%(len(d['raw'])//8),d['raw']))
        if d['dt']==1: return list(struct.unpack('<%df'%(len(d['raw'])//4),d['raw']))
    return d.get('i64') or d.get('fl')
consts={}
macs_total=0; rows=[]
for n in nodes:
    op=n['op']; ins=[sh.get(i) for i in n['in']]; a=n['attr']; out=None; macs=0; desc=''
    try:
        if op=='Constant':
            out=None
        if op in('Conv','ConvInteger','QLinearConv'):
            x=ins[0] if op!='QLinearConv' else ins[0]; w=ins[1] if op!='QLinearConv' else ins[3]
            k=a.get('kernel_shape',{}).get('ints') or w[2:]; s=a.get('strides',{}).get('ints',[1,1]); p=a.get('pads',{}).get('ints',[0,0,0,0]); gr=a.get('group',{}).get('i',1); dl=a.get('dilations',{}).get('ints',[1,1])
            H=(x[2]+p[0]+p[2]-dl[0]*(k[0]-1)-1)//s[0]+1; W=(x[3]+p[1]+p[3]-dl[1]*(k[1]-1)-1)//s[1]+1
            out=[x[0],w[0],H,W]; macs=w[0]*w[1]*k[0]*k[1]*H*W
            kind='dw' if gr==x[1] and gr>1 else ('pw' if k==[1,1] else 'conv')
            desc=f"{kind} {k[0]}x{k[1]} s{s[0]} g{gr} {x[1]}->{w[0]}"
        elif op in('MaxPool','AveragePool'):
            x=ins[0];k=a['kernel_shape']['ints'];s=a.get('strides',{}).get('ints',[1,1]);p=a.get('pads',{}).get('ints',[0,0,0,0])
            ce=a.get('ceil_mode',{}).get('i',0); f=math.ceil if ce else math.floor
            out=[x[0],x[1],f((x[2]+p[0]+p[2]-k[0])/s[0])+1,f((x[3]+p[1]+p[3]-k[1])/s[1])+1]; desc=f"{k[0]}x{k[1]} s{s[0]}"
        elif op in('GlobalAveragePool',):
            out=ins[0][:2]+[1,1]
        elif op in('Relu','PRelu','Dropout','Sigmoid','BatchNormalization','Clip','LeakyRelu','Identity','Exp','Sqrt','Neg','Abs','QuantizeLinear','DequantizeLinear','Tanh','HardSigmoid','HardSwish','Softmax','Cast','Sign','Reciprocal','Floor'):
            out=ins[0]
        elif op in('Add','Mul','Sub','Div','Pow','Max','Min'):
            c=[x for x in ins if x is not None]; out=max(c,key=lambda x:(len(x),math.prod(x)))
        elif op=='Concat':
            ax=a['axis']['i']; c=ins[0][:]; ax=ax%len(c); c[ax]=sum(x[ax] for x in ins); out=c
        elif op in('Flatten',):
            x=ins[0]; ax=a.get('axis',{}).get('i',1); out=[math.prod(x[:ax]),math.prod(x[ax:])]
        elif op in('Gemm','MatMul'):
            x=ins[0]; w=ins[1]; tb=a.get('transB',{}).get('i',0)
            o=w[0] if (op=='Gemm' and tb) else w[-1]; out=x[:-1]+[o]; macs=math.prod(x)*o; desc=f"{x[-1]}->{o}"
        elif op=='Reshape':
            tgt=cval(n['in'][1]) or consts.get(n['in'][1]); x=ins[0]; t=list(tgt)
            for i,v in enumerate(t):
                if v==0: t[i]=x[i]
            if -1 in t: t[t.index(-1)]=math.prod(x)//math.prod(v for v in t if v!=-1)
            out=t
        elif op=='Transpose':
            pm=a['perm']['ints']; out=[ins[0][i] for i in pm]
        elif op in('Resize','Upsample'):
            sc=cval(n['in'][-1]) if len(n['in'])>1 else None
            x=ins[0]
            if sc and len(sc)==4 and sc[2]<20: out=[int(x[i]*sc[i]) for i in range(4)]
            elif sc and len(sc)==4: out=[int(v) for v in sc]
            desc=f"mode={a.get('mode',{}).get('s',b'').decode()} scales={sc}"
        elif op=='Shape': out=[len(ins[0])]
        elif op=='Slice' or op=='Gather' or op=='Squeeze' or op=='Unsqueeze': out=None
    except Exception as e:
        desc+=f' (shape? {e})'
    for o in n['out']: 
        if out is not None: sh[o]=out
    macs_total+=macs
    rows.append((op,desc,ins[0] if ins else None,out,macs))
if '-v' in sys.argv:
    for r in rows: print(f"{r[0]:<18}{r[1]:<32}{str(r[2]):<22}->{str(r[3]):<22}{r[4]/1e6:8.2f} MMAC")
print('total MMAC',round(macs_total/1e6,1))
kinds=collections.Counter(); km=collections.Counter()
for r in rows:
    if r[0] in('Conv','QLinearConv','ConvInteger'): kk=r[1].split()[0]+' '+r[1].split()[1]+' '+r[1].split()[2]; kinds[kk]+=1; km[kk]+=r[4]
for k,v in kinds.most_common(): print(f"  {k:<16} x{v:<4} {km[k]/1e6:8.1f} MMAC")
