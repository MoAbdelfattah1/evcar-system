#!/usr/bin/env python3
"""Acquire hash-identified Sioux Falls files directly from their source.

Read the source's academic-research-use notice before acquisition:
https://github.com/bstabler/TransportationNetworks#license
These provider files are not included in this preparation tool.
"""
from __future__ import annotations
import argparse,hashlib,json,urllib.request,subprocess
from pathlib import Path
from prepare_display_network import NATIVE_HASHES
BASE='https://raw.githubusercontent.com/bstabler/TransportationNetworks/master/SiouxFalls/'
def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--transport',choices=['urllib','curl'],default='urllib');a=p.parse_args(argv)
 out=a.output.resolve()
 if out.exists() and any(out.iterdir()):raise RuntimeError('Use a new empty native-source directory')
 received=[]
 # Verify before committing any scientific input. A changed upstream file must
 # not silently substitute for the selected retained source edition.
 for name,expected in NATIVE_HASHES.items():
  url=BASE+name
  if a.transport=='curl':
   data=subprocess.run(['curl','--fail','--location','--silent','--show-error','--max-time','40',url],check=True,capture_output=True).stdout
  else:
   with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'EVCN-source-acquisition/1'}),timeout=40) as response:data=response.read()
  actual=hashlib.sha256(data).hexdigest()
  if actual!=expected:raise RuntimeError('Upstream identity differs for '+name)
  received.append((name,data,{'file':name,'url':url,'bytes':len(data),'sha256':actual}))
 out.mkdir(parents=True,exist_ok=True)
 for name,data,record in received:(out/name).write_bytes(data)
 (out/'ACQUISITION_RECEIPT.json').write_text(json.dumps({'source_use_notice':'https://github.com/bstabler/TransportationNetworks#license','scope':'Direct source acquisition; no open rehosting licence asserted','transport':a.transport,'files':[x[2] for x in received]},indent=2)+'\n')
 print('Acquired and verified',len(received),'native source files at',out)
if __name__=='__main__':main()
