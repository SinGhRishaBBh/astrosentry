# Fink ZTF API Live Audit Report

- **Base URL**: `https://api.ztf.fink-portal.org`
- **Sampled Objects**: 8 requested, 8 returned
- **Total Observations**: 5448
- **Distinct Fields Observed**: 172

## 1. Schema Endpoint (`/api/v1/schema`)
- Top-level schema sections: `['Fink on-the-fly added values (v:)', 'Fink science module outputs (d:)', 'ZTF original cutouts (b:)', 'ZTF original fields (i:)']`

## 2. Sampled Objects & Target Class Probe
| Object ID | Target Group | Query Class | Observations |
|---|---|---|---|
| `ZTF26acbepnu` | Supernovae | `SN candidate` | 52 |
| `ZTF26acesgho` | Supernovae | `SN candidate` | 39 |
| `ZTF17aabohup` | Variable Stars | `RRLyr` | 347 |
| `ZTF17aacqrnd` | Variable Stars | `RRLyr` | 919 |
| `ZTF19aawtgfv` | AGN | `AGN` | 1340 |
| `ZTF19abeggnc` | AGN | `AGN` | 420 |
| `ZTF18abuspsx` | CVs | `Nova` | 790 |
| `ZTF18aawacbg` | CVs | `Nova` | 1541 |

## 3. Key Field Verification
| Fink Field | Non-Missing / Present Count | Internal Mapping |
|---|---|---|
| `i:objectId` | 5448 | `objectId` |
| `i:jd` | 5448 | `mjd` (`jd - 2400000.5`) |
| `i:magpsf` | 5448 | `mag` |
| `i:sigmapsf` | 5448 | `magerr` |
| `i:fid` | 5448 | `fid` (1=g, 2=r) |
| `i:ra` | 5448 | `ra` |
| `i:dec` | 5448 | `dec` |
| `v:classification` | 5448 | `class` |
| `i:rb` / `i:drb` / `i:nbad` | 5448 / 5448 / 5448 | `quality_flags` |

## 4. Filter IDs (`i:fid`) & Classifications (`v:classification`)
- **Filter IDs**: `{'2': 3062, '1': 2386}` (1 = ZTF-g, 2 = ZTF-r)
- **Observed `v:classification` values**: `{'SN candidate': 62, 'Unknown': 1668, 'Ambiguous': 22, 'Early SN Ia candidate': 1, 'AGN': 250, 'RRLyrae': 332, 'Nova': 2262, 'RRLyr': 840, 'LPV*': 1, 'LP*_Candidate': 1, 'Star': 8, 'Blue': 1}`

## 5. Class Probe Counts (`/api/v1/latests`, n=5)
```json
{
  "SN candidate": 5,
  "RRLyr": 5,
  "AGN": 5,
  "CV*": 0,
  "CataclysmicV*": 0,
  "Nova": 5
}
```
