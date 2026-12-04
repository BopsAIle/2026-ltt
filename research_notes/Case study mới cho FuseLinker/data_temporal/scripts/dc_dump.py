import sys, csv, pg8000.native as pg
out = sys.argv[1]
c = pg.Connection(user="drugman", password="dosage", host="unmtid-dbs.net", port=5433, database="drugcentral", timeout=600)
Q = {
 "approval": "select a.struct_id, s.name, a.type, a.approval, a.orphan from approval a join structures s on s.id=a.struct_id",
 "identifier": "select struct_id, id_type, identifier from identifier where id_type in ('DRUGBANK_ID','UMLSCUI','CHEMBL_ID','MESH_DESCRIPTOR_UI','MESH_SUPPLEMENTAL_RECORD_UI','RXNORM','UNII')",
 "omop": "select struct_id, relationship_name, umls_cui, snomed_conceptid, concept_name, cui_semantic_type from omop_relationship",
 "doid_xref": "select doid, source, xref from doid_xref",
 "dti": "select a.struct_id, s.name, a.gene, a.accession, a.organism, a.act_source, a.moa, a.action_type, r.dp_year, r.pmid from act_table_full a join structures s on s.id=a.struct_id left join reference r on a.act_ref_id=r.id",
 "structures": "select id, name, status, cas_reg_no from structures",
}
for k, q in Q.items():
    rows = c.run(q)
    with open(f"{out}/{k}.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow([col["name"] for col in c.columns]); w.writerows(rows)
    print(k, len(rows))
