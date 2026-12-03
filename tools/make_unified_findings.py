"""Build ``Unified-Findings.csv`` (the findings table read by ``mp_pipeline_v2.py``) from the official
PROSTATEx lesion-information file ``ProstateX-Findings-Train.csv`` distributed by The Cancer Imaging Archive.

mp_pipeline_v2.py uses only the columns ``dataset``, ``proxid``, ``fid``, ``pos`` and ``zone`` of this table
(the scanner position and prostate zone of each PROSTATEx finding).

Usage: python tools/make_unified_findings.py ProstateX-Findings-Train.csv Unified-Findings.csv
"""
import sys
import pandas as pd

src, dst = sys.argv[1], sys.argv[2]
f = pd.read_csv(src)
out = pd.DataFrame({'dataset': 'ProstateX', 'proxid': f['ProxID'], 'fid': f['fid'],
                    'pos': f['pos'], 'zone': f['zone'], 'ClinSig': f.get('ClinSig')})
out.drop_duplicates(['proxid', 'fid']).to_csv(dst, index=False)
print('Wrote', dst, len(out), 'findings')
