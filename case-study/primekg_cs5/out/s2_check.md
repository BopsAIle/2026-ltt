# S2 check

- queries: 384; new disease->phenotype edges (variant B): 9702
- truncated at 256 tokens: T1 0, T2 39
- re-encode 200 PrimeKG disease profiles vs stored fp_name_rich: cosine min 0.99998, mean 1.00000
- mean cosine T1 vs T2: 0.969

## Example

```
Disease: encephalitis, acute, infection (viral)-induced, susceptibility to, 11.
Disease: encephalitis, acute, infection (viral)-induced, susceptibility to, 11. Symptoms: Viral encephalitis, Intrauterine growth retardation, Mild global developmental delay.
Graph Context: Node 'encephalitis, acute, infection (viral)-induced, susceptibility to, 11' (Disease) has 2 connections (in: 0, out: 2, role: sparse node).
presents with phenotype (2 connections): Mild global developmental delay; Intrauterine growth retardation.
```
