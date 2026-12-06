#!/usr/bin/env python3
"""Prepare the recorded-analysis display tables from acquired Sioux Falls data.

This executes the original authored network constructor, not the simulation.
Native provider data are acquired separately and are not bundled with this tool.
"""
from __future__ import annotations
import argparse,hashlib,json,os,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
NATIVE_HASHES={
 'SiouxFalls_flow.tntp':'5d0b83a22ecc3ce79dabb2b2972162b78c5eda571dcb5b3687429d8397654fee',
 'SiouxFalls_net.tntp':'ace99b24cec69c273ff0cf3d6d074110177f0cc0ae24b0c7a9f4f4cb5e27635c',
 'SiouxFalls_node.tntp':'91c0b954dcfc6f6f08f48de1ce9d245261f5188a33aef76acf3ce1fff0809969',
 'SiouxFalls_trips.tntp':'56f9566857f3f66730fd5c4232258d7ee3ac2931a476526331afd062f4958de7',
}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(argv=None):
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--native-root',required=True,type=Path)
 parser.add_argument('--output',required=True,type=Path)
 args=parser.parse_args(argv);native=args.native_root.resolve();out=args.output.resolve()
 if out.exists() and any(out.iterdir()):raise RuntimeError('Use a new empty output directory')
 identities=[]
 for name,expected in NATIVE_HASHES.items():
  p=native/name
  if not p.is_file() or digest(p)!=expected:raise RuntimeError('Missing or changed native source: '+name)
  identities.append({'file':name,'bytes':p.stat().st_size,'sha256':expected})
 os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
 sys.path.insert(0,str(HERE/'vendor'))
 from evcn.network.build_network import build_six_district_network
 config=json.loads((HERE/'authored_settings/network_configuration.json').read_text())
 config['network']['sioux_falls_dir']=str(native)
 config['network']['road_speed_source']=str(HERE/'authored_settings/german_road_standards.csv')
 config['network']['road_capacity_source']=str(HERE/'authored_settings/HCM_2016_capacity_by_road_type.csv')
 graph,distances,nodes,links,stations,summary,*rest=build_six_district_network(config)
 out.mkdir(parents=True,exist_ok=True)
 for name,frame in [('district_nodes.csv',nodes),('district_links.csv',links),('district_stations.csv',stations)]:frame.to_csv(out/name,index=False)
 import numpy,pandas,networkx
 report={'scope':'Original network preparation only; no physical simulation or input substitution','native_sources':identities,'source_tables_used_by_constructor':['SiouxFalls_net.tntp','SiouxFalls_node.tntp'],'other_native_identities_checked':['SiouxFalls_flow.tntp','SiouxFalls_trips.tntp'],'node_count':len(nodes),'link_count':len(links),'station_count':len(stations),'chargers':int(stations.num_chargers.sum()),'files':[{'file':n,'bytes':(out/n).stat().st_size,'sha256':digest(out/n)} for n in ['district_nodes.csv','district_links.csv','district_stations.csv']],'environment':{'python':sys.version,'numpy':numpy.__version__,'pandas':pandas.__version__,'networkx':networkx.__version__}}
 (out/'PREPARATION_REPORT.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
