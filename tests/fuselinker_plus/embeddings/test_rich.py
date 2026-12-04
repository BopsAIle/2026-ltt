"""Tests for the rich embedding pipeline (plan/quy_trinh_tao_embedding_text_va_graph_chuan_nhat.md).

Run from /home/anhlq/Documents/2026-ltt:
    python -m unittest tests.fuselinker_plus.embeddings.test_rich
"""
import unittest

from fuselinker_plus.embeddings import checks_rich as C
from fuselinker_plus.embeddings import names_rich as N
from fuselinker_plus.embeddings import verbalize_rich as V
from fuselinker_plus.embeddings.common import RAW

PHRASES = {"T": {"out": "treats", "in": "is treated by"}, "I": {"sym": "interacts with"}}


def table(ids, typ="Thing", names=None):
    names = names or {}
    return {n: {"name": names.get(n, f"name_{n}"), "type": typ} for n in ids}


# =========================================================================== Bên 1: pure helpers
class TestDrugNames(unittest.TestCase):
    def test_strip_simple_and_compound_tags(self):
        self.assertEqual(N.strip_pharm_tags("Tilmacoxib (JAN/USAN/INN)"), "Tilmacoxib")
        self.assertEqual(N.strip_pharm_tags("X (JP19/USP)"), "X")
        self.assertEqual(N.strip_pharm_tags("Y (INN/BAN)"), "Y")

    def test_strip_rare_tags_from_plan(self):
        for raw in ("A (BAN)", "A (DCF)", "A (Non-JPS)", "A (prop.INN)", "A (USP XXXII)", "A (USP XXX)", "A (NF)"):
            self.assertEqual(N.strip_pharm_tags(raw), "A", raw)

    def test_strip_repeats_but_keeps_isotope_and_descriptions(self):
        self.assertEqual(N.strip_pharm_tags("Iomazenil (123I) (JAN/INN)"), "Iomazenil (123I)")
        self.assertEqual(N.strip_pharm_tags("Technetium (99mTc) sestamibi"), "Technetium (99mTc) sestamibi")
        self.assertEqual(N.strip_pharm_tags("Insulin (genetical recombination)"), "Insulin (genetical recombination)")

    def test_brand_names_dropped_and_tags_cut(self):
        name, others = N.kegg_drug_names("Imatinib mesylate (USAN); Imatinib mesilate (JAN); Gleevec (TN); Glivec (TN)")
        self.assertEqual((name, others), ("Imatinib mesylate", ["Imatinib mesilate"]))

    def test_other_names_max_three_and_deduplicated(self):
        raw = ("Water (JP19/USP); Purified water (JP19); Purified water in containers (JP19); Water, purified (USP); "
               "Sterile purified water in containers (JP19); WATER (INN)")
        name, others = N.kegg_drug_names(raw)
        self.assertEqual(name, "Water")
        self.assertEqual(others, ["Purified water", "Purified water in containers", "Water, purified"])

    def test_drug_profile(self):
        self.assertEqual(N.drug_profile("Imatinib mesylate", ["Imatinib mesilate"]),
                         "Drug: Imatinib mesylate. Other names: Imatinib mesilate.")
        self.assertEqual(N.drug_profile("Olprinone hydrochloride hydrate", []), "Drug: Olprinone hydrochloride hydrate.")


class TestGeneProfile(unittest.TestCase):
    PLCE1 = {"symbol": "PLCE1", "description": "phospholipase C epsilon 1", "synonyms": ["NPHS3", "PLCE", "PPLC"],
             "other_designations": ["1-phosphatidylinositol 4,5-bisphosphate phosphodiesterase epsilon-1",
                                    "PLC-epsilon-1", "pancreas-enriched phospholipase C"]}

    def test_plan_example_plce1(self):
        name, profile = N.gene_profile(self.PLCE1, ["Phospholipases", "C2 domain containing phospholipases"], "")
        self.assertEqual(name, "PLCE1 (phospholipase C epsilon 1)")
        self.assertEqual(profile,
                         "Gene: PLCE1 (phospholipase C epsilon 1). Synonyms: NPHS3, PLCE, PPLC. "
                         "Also known as: 1-phosphatidylinositol 4,5-bisphosphate phosphodiesterase epsilon-1; "
                         "PLC-epsilon-1. Gene family: Phospholipases; C2 domain containing phospholipases.")

    def test_limits_and_dedup_of_other_designations(self):
        rec = {"symbol": "ABC1", "description": "abc protein 1", "synonyms": list("abcdefgh"),
               "other_designations": ["ABC protein 1", "abc1", "first alt", "second alt", "third alt"]}
        _, profile = N.gene_profile(rec, ["g1", "g2", "g3", "g4"], "Fam A")
        self.assertIn("Synonyms: a, b, c, d, e, f.", profile)
        self.assertIn("Also known as: first alt; second alt.", profile)
        self.assertIn("Gene family: g1; g2; g3.", profile)
        self.assertTrue(profile.endswith("Protein family: Fam A."))

    def test_empty_fields_are_omitted(self):
        rec = {"symbol": "X", "description": "", "synonyms": [], "other_designations": []}
        self.assertEqual(N.gene_profile(rec, [], ""), ("X", "Gene: X."))


class TestKeggDisease(unittest.TestCase):
    FLAT = """ENTRY       H00001                      Disease
NAME        B-cell acute lymphoblastic leukemia;
            B-cell acute lymphocytic leukemia
  SUBGROUP  Philadelphia chromosome positive acute lymphoblastic leukemia
            B-cell lymphoblastic lymphoma [DS:H00099]
  SUPERGRP  Non-Hodgkin lymphoma [DS:H02418]
DESCRIPTION Acute lymphocytic leukemia (ALL) mentions ETV6
            and more text
CATEGORY    Cancer
///
ENTRY       H00003                      Disease
NAME        Acute myeloid leukemia
///
"""
    BRITE = """+H	Disease
!
A02 Neoplasms
B  Neoplasms of haematopoietic or lymphoid tissues
C    2A60  Acute myeloid leukaemias and related precursor neoplasms
D      H00003  Acute myeloid leukemia
C    Precursor lymphoid neoplasms
D      2A70  Precursor B-lymphoblastic neoplasms
E        H00001  B-cell acute lymphoblastic leukemia
E        H09999  Nested parent disease
F          H08888  Child of a disease line
C    Precursor lymphoid neoplasms again
D      H00009  Disease under uncoded group
B  Other
C    2B00  Another place
D      H00001  B-cell acute lymphoblastic leukemia
"""

    def test_flat_subfields(self):
        flat = N.parse_kegg_disease_flat(self.FLAT)
        self.assertEqual(flat["H00001"]["SUPERGRP"], ["Non-Hodgkin lymphoma"])
        self.assertEqual(flat["H00001"]["SUBGROUP"], ["Philadelphia chromosome positive acute lymphoblastic leukemia",
                                                      "B-cell lymphoblastic lymphoma"])
        self.assertEqual(flat["H00003"], {"SUPERGRP": [], "SUBGROUP": []})

    def test_icd11_parent_first_occurrence_code_stripped(self):
        par = N.parse_icd11_parents(self.BRITE)
        self.assertEqual(par["H00001"], "Precursor B-lymphoblastic neoplasms")
        self.assertEqual(par["H00003"], "Acute myeloid leukaemias and related precursor neoplasms")
        self.assertEqual(par["H00009"], "Precursor lymphoid neoplasms again")

    def test_icd11_parent_skips_disease_lines(self):
        self.assertEqual(N.parse_icd11_parents(self.BRITE)["H08888"], "Precursor B-lymphoblastic neoplasms")

    def test_plan_example_h00001(self):
        flat = N.parse_kegg_disease_flat(self.FLAT)["H00001"]
        prof = N.kegg_disease_profile("B-cell acute lymphoblastic leukemia; B-cell acute lymphocytic leukemia",
                                      flat, "Precursor B-lymphoblastic neoplasms")
        self.assertEqual(prof, ("B-cell acute lymphoblastic leukemia",
                                "Disease: B-cell acute lymphoblastic leukemia. Synonyms: B-cell acute lymphocytic "
                                "leukemia. Broader disease: Non-Hodgkin lymphoma. Subtypes: Philadelphia chromosome "
                                "positive acute lymphoblastic leukemia; B-cell lymphoblastic lymphoma. ICD-11 entity: "
                                "Precursor B-lymphoblastic neoplasms."))

    def test_disease_limits(self):
        flat = {"SUPERGRP": list("abcd"), "SUBGROUP": list("pqrst")}
        _, prof = N.kegg_disease_profile("D; s1; s2; s3; s4; s5", flat, "")
        self.assertEqual(prof, "Disease: D. Synonyms: s1; s2; s3; s4. Broader disease: a; b; c. Subtypes: p; q; r; s.")


class TestHetionetDisease(unittest.TestCase):
    OBO = """format-version: 1.2

[Term]
id: DOID:10763
name: hypertension
alt_id: DOID:1111
def: "An artery disease characterized by chronic elevated blood pressure in the arteries." [url:https\\://en.wikipedia.org/wiki/Hypertension]
synonym: "HTN" EXACT OMO:0003012 []
synonym: "hyperpiesia" EXACT []
synonym: "hypertensive disease" RELATED []
synonym: "Hypertension" EXACT []
synonym: "vascular hypertensive disorder" EXACT []

[Term]
id: DOID:10534
name: stomach cancer
def: "A gastrointestinal system cancer that is located_in the stomach." [url:http\\://x]

[Typedef]
id: located_in
name: located in
"""

    def test_obo_parse_exact_synonyms_def_altid(self):
        do = N.parse_obo(self.OBO)
        self.assertEqual(do["DOID:10763"]["synonyms"], ["HTN", "hyperpiesia", "Hypertension", "vascular hypertensive disorder"])
        self.assertEqual(do["DOID:1111"]["name"], "hypertension")
        self.assertEqual(do["DOID:10534"]["def"], "A gastrointestinal system cancer that is located in the stomach.")
        self.assertNotIn("located_in", do)

    def test_plan_example_hypertension(self):
        rec = N.parse_obo(self.OBO)["DOID:10763"]
        self.assertEqual(N.hetionet_disease_profile("hypertension", rec),
                         "Disease: hypertension. Synonyms: HTN; hyperpiesia; vascular hypertensive disorder. "
                         "Definition: An artery disease characterized by chronic elevated blood pressure in the arteries.")

    def test_disease_without_do_record(self):
        self.assertEqual(N.hetionet_disease_profile("x disease", None), "Disease: x disease.")


class TestNcit(unittest.TestCase):
    OWL = """    <owl:Class rdf:about="http://ncicb.nci.nih.gov/xml/owl/EVS/Thesaurus.owl#C401">
        <P108>Curcumin</P108>
        <P207>C0010467</P207>
        <P90>(E,E)-1,7-Bis(4-hydroxy-3-methoxyphenyl)-1,6-heptadiene-3,5-dione</P90>
        <P90>C.I. 75300</P90>
        <P90>C.I. Natural Yellow 3</P90>
        <P90>CURCUMIN</P90>
        <P90>Curcumin</P90>
        <P90>Diferuloylmethane</P90>
        <P90>Turmeric Yellow</P90>
        <P90>curcumin</P90>
    </owl:Class>
    <owl:Class rdf:about="http://ncicb.nci.nih.gov/xml/owl/EVS/Thesaurus.owl#C2">
        <P207>C0000002</P207>
        <P90>A &amp; B</P90>
    </owl:Class>
"""

    def test_parse_by_cui_in_file_order(self):
        by_cui = N.parse_ncit_lines(self.OWL.splitlines())
        self.assertEqual(by_cui["C0010467"][:3], ["(E,E)-1,7-Bis(4-hydroxy-3-methoxyphenyl)-1,6-heptadiene-3,5-dione",
                                                  "C.I. 75300", "C.I. Natural Yellow 3"])
        self.assertEqual(by_cui["C0000002"], ["A & B"])

    def test_plan_example_curcumin(self):
        cands = N.parse_ncit_lines(self.OWL.splitlines())["C0010467"]
        self.assertEqual(N.filter_ncit_synonyms(cands, "Curcumin", ["curcumin"]),
                         ["C.I. Natural Yellow 3", "Diferuloylmethane", "Turmeric Yellow"])
        self.assertEqual(N.suppkg_profile("Curcumin", ["C.I. Natural Yellow 3", "Diferuloylmethane", "Turmeric Yellow"]),
                         "Entity: Curcumin. Also called: C.I. Natural Yellow 3; Diferuloylmethane; Turmeric Yellow.")

    def test_filter_drops_terms_punctuation_insensitive_and_caps_five(self):
        cands = ["Vit-C", "vit c", "a", "b", "c", "d", "e", "f"]
        self.assertEqual(N.filter_ncit_synonyms(cands, "X", ["VIT C"]), ["a", "b", "c", "d", "e"])

    def test_dc_node_maps_to_umls_cui(self):
        self.assertEqual(N.ncit_cui("DC0010467"), "C0010467")
        self.assertEqual(N.ncit_cui("C0010467"), "C0010467")

    def test_entity_without_synonyms(self):
        self.assertEqual(N.suppkg_profile("root", []), "Entity: root.")


class TestUnnamedAndJoin(unittest.TestCase):
    def test_unnamed_name_has_no_id_profile_has_id(self):
        self.assertEqual(N.unnamed_record("N00289", "KEGG network"),
                         ("an unnamed KEGG network", "KEGG network: an unnamed KEGG network (ID: N00289)."))
        self.assertEqual(N.unnamed_record("HSA:11644", "Gene"),
                         ("an unnamed gene", "Gene: an unnamed gene (ID: HSA:11644)."))

    def test_join_never_doubles_the_period(self):
        self.assertEqual(N.join_profile(["Disease: x", "Definition: ends with dot."]), "Disease: x. Definition: ends with dot.")


# =========================================================================== Bên 2: verbalize
def texts(segs):
    return [s["text"] for s in segs]


class TestVerbalizeRich(unittest.TestCase):
    def test_anchor_directed_only_and_singular(self):
        out = V.verbalize_rich([("p", "T", "g")], list("pg"), table("pg", "Gene"), PHRASES)
        self.assertEqual(out["g"][0]["text"],
                         "Graph Context: Node 'name_g' (Gene) has 1 connection (in: 1, out: 0, role: leaf node).")
        self.assertEqual(out["g"][1]["text"], "is treated by (1 connection): name_p.")
        self.assertEqual(out["g"][0]["weight"], 1)

    def test_isolated_node(self):
        out = V.verbalize_rich([("a", "T", "b")], list("abz"), table("abz"), PHRASES)
        self.assertEqual(texts(out["z"]),
                         ["Graph Context: Node 'name_z' (Thing) is an isolated entity with 0 connections in the training network."])
        self.assertEqual(out["z"][0]["weight"], 1)

    def test_undirected_count_is_separate(self):
        edges = [("a", "I", "b"), ("c", "I", "a"), ("a", "T", "d")]
        out = V.verbalize_rich(edges, list("abcd"), table("abcd"), PHRASES)
        self.assertEqual(out["a"][0]["text"],
                         "Graph Context: Node 'name_a' (Thing) has 3 connections (in: 0, out: 1, undirected: 2, role: sparse node).")

    def test_roles(self):
        self.assertEqual([V.role(d) for d in (1, 2, 5, 6, 50, 51)],
                         ["leaf node", "sparse node", "sparse node", "moderate-degree bridge", "moderate-degree bridge", "hub node"])

    def test_small_group_sorted_by_degree_then_index(self):
        # x treats b, a, c ; c has extra degree; a and b tie at 1 -> node order (b before a)
        edges = [("x", "T", "b"), ("x", "T", "a"), ("x", "T", "c"), ("y", "T", "c")]
        out = V.verbalize_rich(edges, ["x", "b", "a", "c", "y"], table("xbacy"), PHRASES)
        seg = out["x"][1]
        self.assertEqual(seg["text"], "treats (3 connections): name_b; name_a; name_c.")
        self.assertEqual(seg["neighbor_ids"], ["b", "a", "c"])
        self.assertEqual((seg["rel"], seg["dir"], seg["weight"]), ("T", "out", 3))

    def test_hybrid_two_hubs_three_specific(self):
        # x treats n1..n7; extra degree: n7 +4, n6 +3, n5 +2, n4 +1
        edges = [("x", "T", f"n{i}") for i in range(1, 8)]
        for i, extra in ((7, 4), (6, 3), (5, 2), (4, 1)):
            edges += [(f"y{i}_{j}", "T", f"n{i}") for j in range(extra)]
        order = ["x"] + [f"n{i}" for i in range(1, 8)] + sorted({h for h, _, _ in edges} - {"x"})
        out = V.verbalize_rich(edges, order, table(order), PHRASES)
        seg = out["x"][1]
        self.assertEqual(seg["text"], "treats (7 connections): name_n1; name_n2; name_n3; general hubs: name_n7; name_n6.")
        self.assertEqual(seg["neighbor_ids"], ["n1", "n2", "n3", "n7", "n6"])

    def test_homonym_neighbour_dropped_from_list_and_nr_but_counted_in_d(self):
        names = {"x": "Tuberculosis", "t": "tuberculosis "}
        out = V.verbalize_rich([("x", "T", "t"), ("x", "T", "a")], list("xta"), table("xta", names=names), PHRASES)
        self.assertIn("has 2 connections", out["x"][0]["text"])
        self.assertEqual(out["x"][1]["text"], "treats (1 connection): name_a.")
        self.assertEqual(out["x"][1]["weight"], 1)

    def test_neighbour_degree_from_the_given_graph_only(self):
        # in the full graph h is a hub; in the subset it has degree 1 like the others
        sub = [("x", "T", n) for n in "abcdefh"]
        full = sub + [(f"z{i}", "T", "h") for i in range(5)]
        order = list("xabcdefh") + [f"z{i}" for i in range(5)]
        names = table(order)
        self.assertIn("general hubs: name_h", V.verbalize_rich(full, order, names, PHRASES)["x"][1]["text"])
        self.assertIn("general hubs: name_a; name_b", V.verbalize_rich(sub, order, names, PHRASES)["x"][1]["text"])

    def test_dedup_self_loops_and_symmetric_canonical(self):
        edges = [("a", "I", "b"), ("b", "I", "a"), ("a", "T", "a"), ("a", "T", "c"), ("a", "T", "c")]
        out = V.verbalize_rich(edges, list("abc"), table("abc"), PHRASES)
        self.assertIn("has 2 connections (in: 0, out: 1, undirected: 1", out["a"][0]["text"])
        self.assertEqual(sorted(texts(out["a"][1:])), ["interacts with (1 connection): name_b.", "treats (1 connection): name_c."])

    def test_anchor_first_then_larger_groups(self):
        edges = [("x", "T", "a"), ("b", "T", "x"), ("c", "T", "x")]
        out = V.verbalize_rich(edges, list("xabc"), table("xabc"), PHRASES)
        self.assertEqual([s["rel"] for s in out["x"]], ["anchor", "T", "T"])
        self.assertEqual([s["dir"] for s in out["x"][1:]], ["in", "out"])


# =========================================================================== checks: leak audit
class TestLeakAudit(unittest.TestCase):
    def segs(self, edges, order="xyzw"):
        return V.verbalize_rich(edges, list(order), table(order), PHRASES)

    def test_heldout_triple_listed_is_a_violation(self):
        segs = self.segs([("x", "T", "y")])
        self.assertEqual(C.leak_violations(segs, [("x", "T", "y")], PHRASES), 2)   # x->y in x's out and y's in

    def test_same_pair_other_relation_or_direction_is_legit(self):
        segs = self.segs([("x", "T", "y"), ("z", "I", "w")])
        self.assertEqual(C.leak_violations(segs, [("y", "T", "x"), ("x", "I", "y")], PHRASES), 0)

    def test_symmetric_heldout_either_order(self):
        segs = self.segs([("z", "I", "w")])
        self.assertEqual(C.leak_violations(segs, [("w", "I", "z")], PHRASES), 2)

    def test_every_listed_neighbour_is_backed_by_an_edge(self):
        segs = self.segs([("x", "T", "y"), ("w", "I", "z")])
        self.assertEqual(C.unsupported_listings(segs, [("x", "T", "y"), ("w", "I", "z")], PHRASES), 0)
        self.assertEqual(C.unsupported_listings(segs, [("x", "T", "y")], PHRASES), 2)


# =========================================================================== real sources (plan examples)
@unittest.skipUnless((RAW / "kegg" / "drug.tsv").exists(), "raw sources missing")
class TestRealSources(unittest.TestCase):
    def test_kegg50k_examples(self):
        t = N.build_rich("kegg50k", ["HSA:51196", "D01441", "D02042", "H00001", "hsa04024", "N00001", "N00289", "HSA:11644"])
        self.assertEqual(t["HSA:51196"]["profile"],
                         "Gene: PLCE1 (phospholipase C epsilon 1). Synonyms: NPHS3, PLCE, PPLC. Also known as: "
                         "1-phosphatidylinositol 4,5-bisphosphate phosphodiesterase epsilon-1; PLC-epsilon-1. "
                         "Gene family: Phospholipases; C2 domain containing phospholipases.")
        self.assertEqual(t["D01441"]["profile"], "Drug: Imatinib mesylate. Other names: Imatinib mesilate.")
        self.assertEqual(t["D02042"]["profile"], "Drug: Olprinone hydrochloride hydrate.")
        self.assertEqual(t["H00001"]["profile"],
                         "Disease: B-cell acute lymphoblastic leukemia. Synonyms: B-cell acute lymphocytic leukemia. "
                         "Broader disease: Non-Hodgkin lymphoma. Subtypes: Philadelphia chromosome positive acute "
                         "lymphoblastic leukemia; B-cell lymphoblastic lymphoma. ICD-11 entity: Precursor "
                         "B-lymphoblastic neoplasms.")
        self.assertEqual(t["hsa04024"]["profile"], "KEGG pathway: cAMP signaling pathway.")
        self.assertEqual(t["N00001"]["profile"], "KEGG network: EGF-EGFR-RAS-ERK signaling pathway.")
        self.assertEqual((t["N00289"]["name"], t["N00289"]["no_name"]), ("an unnamed KEGG network", True))
        self.assertEqual(t["HSA:11644"]["profile"], "Gene: an unnamed gene (ID: HSA:11644).")
        for v in t.values():
            self.assertNotIn("Category", v["profile"])

    def test_hetionet_examples(self):
        t = N.build_rich("hetionet_aligned", ["Disease::DOID:10763", "Compound::DB00982"])
        self.assertEqual(t["Disease::DOID:10763"]["profile"],
                         "Disease: hypertension. Synonyms: HTN; hyperpiesia; vascular hypertensive disorder. "
                         "Definition: An artery disease characterized by chronic elevated blood pressure in the arteries.")
        self.assertEqual(t["Compound::DB00982"]["profile"], "Compound: Isotretinoin.")

    def test_suppkg_curcumin(self):
        t = N.build_rich("suppkg_v1", ["DC0010467"])
        self.assertEqual(t["DC0010467"]["profile"],
                         "Entity: Curcumin. Also called: C.I. Natural Yellow 3; Diferuloylmethane; Turmeric Yellow.")


if __name__ == "__main__":
    unittest.main()
