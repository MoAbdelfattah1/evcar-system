"""Strict identity checks for the documented native-acquisition preparation.

No source coordinate values are embedded. Known original and reconstructed
identities are separate; no missing or arbitrary changed input is accepted.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math
from pathlib import Path
HERE=Path(__file__).resolve().parent

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def table_fingerprints(path):
 with path.open(newline='') as f:
  reader=csv.DictReader(f);columns=reader.fieldnames;rows=list(reader)
 if not columns or any(None in r or any(v is None for v in r.values()) for r in rows):raise ValueError('Malformed display table')
 non_coordinates=[];canonical=[]
 for row in rows:
  non_coordinates.append([row[c] for c in columns if c not in ('x','y')])
  values=[]
  for c in columns:
   value=row[c]
   if c in ('x','y'):
    number=float(value)
    if not math.isfinite(number):raise ValueError('Nonfinite display coordinate')
    value=format(number,'.12f')
   values.append(value)
  canonical.append(values)
 pack=lambda v:hashlib.sha256(json.dumps(v,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
 return {'columns':columns,'rows':len(rows),'non_coordinate_sha256':pack(non_coordinates),'coordinate_12dp_canonical_sha256':pack(canonical)}

def verify(path,name,profile='retained-exact'):
 certificate=json.loads((HERE/'DISPLAY_TABLE_CERTIFICATE.json').read_text());target=certificate['unique_tables'][name]
 actual=digest(path)
 expected=target['retained_sha256'] if profile=='retained-exact' else target['source_acquired_sha256'] if profile=='source-acquired-tntp-v1' else None
 if expected is None:raise ValueError('Unknown display-table profile: '+profile)
 if actual!=expected:raise ValueError('Display table is not the documented identity for '+profile+': '+str(path))
 facts=table_fingerprints(path)
 for field in ['columns','rows','non_coordinate_sha256','coordinate_12dp_canonical_sha256']:
  if facts[field]!=target[field]:raise ValueError('Display schema/content differs: '+field)
 return {'file':name,'profile':profile,'sha256':actual,**facts,'passed':True}

def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--network-root',required=True,type=Path);p.add_argument('--profile',choices=['retained-exact','source-acquired-tntp-v1'],default='retained-exact');a=p.parse_args(argv)
 print(json.dumps({'files':[verify(a.network_root/n,n,a.profile) for n in ['district_links.csv','district_nodes.csv','district_stations.csv']]},indent=2))
if __name__=='__main__':main()
