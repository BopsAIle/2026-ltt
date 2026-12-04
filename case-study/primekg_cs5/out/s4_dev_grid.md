# S4 — baselines, DEV grid (MRR, filtered, all PrimeKG genes)

- SiblingCopy coverage: 78/384 queries have a PrimeKG name-series sibling with a gene

| baseline | config | DEV MRR |
|---|---|---|
| pop | `{}` | 0.0010 |
| phenocopy | `{"agg": "max"}` | 0.0030 |
| phenocopy | `{"agg": "sum"}` | 0.0053 |
| phenocopy_prop | `{"agg": "max"}` | 0.0018 |
| phenocopy_prop | `{"agg": "sum"}` | 0.0015 |
| metapath | `{"mp": "DPG", "w": 0.0}` | 0.0076 |
| metapath | `{"mp": "DPG", "w": 0.4}` | 0.0058 |
| metapath | `{"mp": "DPG", "w": 0.7}` | 0.0058 |
| metapath | `{"mp": "DPDG", "w": 0.0}` | 0.0047 |
| metapath | `{"mp": "DPDG", "w": 0.4}` | 0.0023 |
| metapath | `{"mp": "DPDG", "w": 0.7}` | 0.0019 |
| metapath | `{"mp": "DPPG", "w": 0.0}` | 0.0006 |
| metapath | `{"mp": "DPPG", "w": 0.4}` | 0.0016 |
| metapath | `{"mp": "DPPG", "w": 0.7}` | 0.0019 |
| metapath | `{"mp": "DPPDG", "w": 0.0}` | 0.0026 |
| metapath | `{"mp": "DPPDG", "w": 0.4}` | 0.0015 |
| metapath | `{"mp": "DPPDG", "w": 0.7}` | 0.0010 |
| metapath | `{"mp": "DPDDG", "w": 0.0}` | 0.0012 |
| metapath | `{"mp": "DPDDG", "w": 0.4}` | 0.0027 |
| metapath | `{"mp": "DPDDG", "w": 0.7}` | 0.0024 |
| metapath | `{"mp": "DPDGG", "w": 0.0}` | 0.0008 |
| metapath | `{"mp": "DPDGG", "w": 0.4}` | 0.0095 |
| metapath | `{"mp": "DPDGG", "w": 0.7}` | 0.0091 |
| metapath | `{"mp": "DPGG", "w": 0.0}` | 0.0004 |
| metapath | `{"mp": "DPGG", "w": 0.4}` | 0.0007 |
| metapath | `{"mp": "DPGG", "w": 0.7}` | 0.0007 |
| metapath_lr | `{"w": 0.0}` | 0.0021 |
| metapath_lr | `{"w": 0.4}` | 0.0061 |
| metapath_lr | `{"w": 0.7}` | 0.0041 |
| ppr | `{"graph": "bio", "alpha": 0.15}` | 0.0020 |
| ppr | `{"graph": "bio", "alpha": 0.3}` | 0.0046 |
| ppr | `{"graph": "bio", "alpha": 0.5}` | 0.0111 |
| ppr | `{"graph": "all", "alpha": 0.15}` | 0.0053 |
| ppr | `{"graph": "all", "alpha": 0.3}` | 0.0060 |
| ppr | `{"graph": "all", "alpha": 0.5}` | 0.0112 |
| nncopy | `{"text": "T1", "k": 1}` | 0.0010 |
| nncopy | `{"text": "T1", "k": 3}` | 0.0009 |
| nncopy | `{"text": "T1", "k": 5}` | 0.0008 |
| nncopy | `{"text": "T1", "k": 10}` | 0.0012 |
| nncopy | `{"text": "T1", "k": 20}` | 0.0011 |
| nncopy | `{"text": "T1", "k": 50}` | 0.0012 |
| nncopy | `{"text": "T2", "k": 1}` | 0.0008 |
| nncopy | `{"text": "T2", "k": 3}` | 0.0047 |
| nncopy | `{"text": "T2", "k": 5}` | 0.0047 |
| nncopy | `{"text": "T2", "k": 10}` | 0.0051 |
| nncopy | `{"text": "T2", "k": 20}` | 0.0078 |
| nncopy | `{"text": "T2", "k": 50}` | 0.0071 |
| text | `{"text": "T1"}` | 0.0006 |
| text | `{"text": "T2"}` | 0.0006 |
| siblingcopy | `{}` | 0.0015 |
| parentcopy | `{"mode": "parent"}` | 0.0025 |
| ontosibcopy | `{"mode": "sib", "maxdesc": 20}` | 0.0017 |
| ontosibcopy | `{"mode": "sib", "maxdesc": 100}` | 0.0018 |
| ontosibcopy | `{"mode": "sib", "maxdesc": 500}` | 0.0018 |
| ontosibcopy | `{"mode": "sib", "maxdesc": 5000}` | 0.0014 |

## chosen

- **pop**: `{}` DEV MRR 0.0010
- **phenocopy**: `{"agg": "sum"}` DEV MRR 0.0053
- **phenocopy_prop**: `{"agg": "max"}` DEV MRR 0.0018
- **metapath**: `{"mp": "DPDGG", "w": 0.4}` DEV MRR 0.0095
- **metapath_lr**: `{"w": 0.4}` DEV MRR 0.0061
- **ppr**: `{"graph": "all", "alpha": 0.5}` DEV MRR 0.0112
- **nncopy**: `{"text": "T2", "k": 20}` DEV MRR 0.0078
- **text**: `{"text": "T2"}` DEV MRR 0.0006
- **siblingcopy**: `{}` DEV MRR 0.0015
- **parentcopy**: `{"mode": "parent"}` DEV MRR 0.0025
- **ontosibcopy**: `{"mode": "sib", "maxdesc": 100}` DEV MRR 0.0018
- **klarnn**: `{"text": "T2"}` DEV MRR 0.0005
