# crude PDF text extractor: inflate Flate streams, pull text from TJ/Tj
import re,zlib,sys
d=open(sys.argv[1],'rb').read()
out=[]
for m in re.finditer(rb'stream\r?\n(.*?)\r?\nendstream',d,re.S):
    try: s=zlib.decompress(m.group(1))
    except Exception: continue
    if b'BT' not in s: continue
    for bt in re.findall(rb'BT(.*?)ET',s,re.S):
        line=[]
        for tj in re.findall(rb'\[(.*?)\]\s*TJ|\((.*?)\)\s*Tj',bt,re.S):
            seg=tj[0] or tj[1]
            parts=re.findall(rb'\(((?:\\.|[^\\)])*)\)|(-?\d+\.?\d*)',seg) if tj[0] else [(seg,b'')]
            for p,n in parts:
                if p: line.append(p.decode('latin1').replace('\\(','(').replace('\\)',')'))
                elif n and float(n)<-200: line.append(' ')
        out.append(''.join(line))
open(sys.argv[2],'w').write('\n'.join(out))
