from datetime import date

from fedlex import download_html, query, run_checks

heute = date.today().isoformat()

query_string = f"""
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
PREFIX jolux: <http://data.legilux.public.lu/resource/ontology/jolux#>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>

SELECT DISTINCT ?SR_Nummer ?Titel ?Abkuerzung ?SR_URI ?consolidation ?dateApplicability
                ?consoManif ?fileUrl WHERE {{

    ?SR_URI rdf:type jolux:ConsolidationAbstract ;
            jolux:classifiedByTaxonomyEntry ?TaxonomyEntry ;
            jolux:isRealizedBy ?ExprAbstract .
    ?TaxonomyEntry skos:notation ?SR_Nummer .

    FILTER(STR(?SR_Nummer) IN (
        "220", "221.213.11",
        "221.214.1", "944.0", "944.3", "942.211", "221.112.944", "241",
        "281.1", "822.11", "210"
    ))

    ?ExprAbstract jolux:language <http://publications.europa.eu/resource/authority/language/DEU> ;
                  jolux:title ?Titel .
    OPTIONAL {{ ?ExprAbstract jolux:titleShort ?Abkuerzung }}

    # Neueste Version mit deutscher HTML-Datei
    ?consolidation jolux:isMemberOf ?SR_URI ;
                   jolux:dateApplicability ?dateApplicability ;
                   jolux:isRealizedBy ?ExprCons .
    ?ExprCons jolux:language <http://publications.europa.eu/resource/authority/language/DEU> ;
              jolux:isEmbodiedBy ?consoManif .
    ?consoManif jolux:userFormat <https://fedlex.data.admin.ch/vocabulary/user-format/html> ;
                jolux:isExemplifiedBy ?fileUrl .

    FILTER(?dateApplicability <= "{heute}"^^xsd:date)

    # (a) keine neuere Version desselben Eintrags
    FILTER NOT EXISTS {{
        ?newer jolux:isMemberOf ?SR_URI ;
               jolux:dateApplicability ?d2 ;
               jolux:isRealizedBy/jolux:isEmbodiedBy ?m2 .
        ?m2 jolux:userFormat <https://fedlex.data.admin.ch/vocabulary/user-format/html> .
        FILTER(?d2 <= "{heute}"^^xsd:date &&
               (?d2 > ?dateApplicability ||
                (?d2 = ?dateApplicability && STR(?newer) > STR(?consolidation))))
    }}

    # (b) kein anderer Eintrag derselben SR-Nummer mit neuerer Version
    #     (filtert alte/abgelöste Einträge wie VMWG 1972, KKG 1994, UWG 1945 weg)
    FILTER NOT EXISTS {{
        ?other jolux:classifiedByTaxonomyEntry ?TaxonomyEntry .
        FILTER(?other != ?SR_URI)
        ?c3 jolux:isMemberOf ?other ;
            jolux:dateApplicability ?d3 .
        FILTER(?d3 <= "{heute}"^^xsd:date && ?d3 > ?dateApplicability)
    }}
}}
ORDER BY ?SR_Nummer
"""


if __name__ == "__main__":
    #ok = run_checks(query_string, query_fn=query, store="F")
    #print(ok)

    df = query(query_string, "F")
    print(df)

    #log = download_html(df, out_dir="data/fedlex_html")
    #print(log)