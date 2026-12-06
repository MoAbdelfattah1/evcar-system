"""Bounded, lossless serialization of chronological per-agent state rows.

Rows are generated in agent/time order. Small temporary time-bin partitions
permit the original output order (time bin, agent) without an in-memory day.
The temporary JSON stores full numeric precision; the final CSV uses the same
pandas formatting and global column dtypes as the original whole-day writer.
"""
from pathlib import Path
from contextlib import ExitStack, contextmanager
import gzip
import json
import tempfile
import pandas as pd


@contextmanager
def _open_text(output_path, compression):
    """Text stream for a state partition. 'gzip_deterministic' (dev39-F6) writes gzip with a fixed header time and no
    stored file name, so identical content gives identical file bytes and hashes; 'gzip' and plain files are unchanged."""
    if compression == 'gzip':
        with gzip.open(output_path,'wt',encoding='utf-8',newline='') as stream:
            yield stream
    elif compression == 'gzip_deterministic':
        import io
        with open(output_path,'wb') as raw, gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as packed, \
                io.TextIOWrapper(packed,encoding='utf-8',newline='') as stream:
            yield stream
    else:
        with open(output_path,'wt',encoding='utf-8',newline='') as stream:
            yield stream


class OrderedStateRows:
    """Explicit marker for complete rows ordered by agent then time bin."""
    def __init__(self, rows):
        self.rows = rows
    def __iter__(self):
        return iter(self.rows)


def write_ordered_state_rows(rows, output_path, compression, chunk_rows=10000):
    """Return the exact row count after streaming a complete CSV partition."""
    if chunk_rows < 1:
        raise ValueError('State-export chunk_rows must be positive')
    output_path = Path(output_path)
    columns = None; kinds = {}; count = 0; previous = None
    with tempfile.TemporaryDirectory(prefix='.state-export-',dir=output_path.parent) as directory:
        directory = Path(directory); paths = {}
        with ExitStack() as stack:
            streams = {}
            for row in rows:
                key = (int(row['agent_id']), int(row['time_bin']))
                if previous is not None and key <= previous:
                    raise ValueError('Streaming state rows must have unique ascending agent/time keys')
                previous = key
                if columns is None:
                    columns = list(row); kinds = {name:set() for name in columns}
                if list(row) != columns:
                    raise ValueError('Streaming state row columns changed within a partition')
                values = list(row.values())
                for name,value in zip(columns,values):
                    kinds[name].add('none' if value is None else 'bool' if isinstance(value,bool) else 'int' if isinstance(value,int) else 'float' if isinstance(value,float) else 'object')
                time_bin = key[1]
                if time_bin not in streams:
                    path = directory / f'bin_{time_bin:06d}.jsonl'; paths[time_bin] = path
                    streams[time_bin] = stack.enter_context(path.open('w',encoding='utf-8',newline=''))
                streams[time_bin].write(json.dumps(values,separators=(',',':'),ensure_ascii=False)+'\n'); count += 1
        # Match whole-frame numeric promotion before writing any chunk.
        dtypes = {}
        for name,types in kinds.items():
            if types <= {'int','float','none'} and types != {'none'}:
                dtypes[name] = 'float64' if 'float' in types or 'none' in types else 'int64'
            elif types == {'bool'}:
                dtypes[name] = 'bool'
            else:
                dtypes[name] = 'object'
        with _open_text(output_path, compression) as destination:
            header = True
            if not count:
                pd.DataFrame().to_csv(destination,index=False,float_format='%.6f',lineterminator='\n')
            for time_bin in sorted(paths):
                batch = []
                def flush():
                    nonlocal header
                    frame = pd.DataFrame(batch,columns=columns).astype(dtypes)
                    frame.to_csv(destination,index=False,header=header,float_format='%.6f',lineterminator='\n')
                    header = False; batch.clear()
                with paths[time_bin].open(encoding='utf-8') as stream:
                    for line in stream:
                        batch.append(json.loads(line))
                        if len(batch) >= chunk_rows:
                            flush()
                if batch:
                    flush()
    return count
