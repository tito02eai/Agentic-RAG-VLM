"""Additional transparent Table IV definitions from already collected ranks, not new queries."""
from common import BANK,HERE,OBJECTS,read,save,sha

def main():
    rows=read(BANK/"results.json")["row_details"]; src=read(BANK/"samples.json")
    methods=["HAA","CLIP","CLIP+outcome"]; totals={}; details={}
    for name in methods:
        by_query={}
        for q,r in rows.items():
            first=r["orders"][name][:3]; assert len(first)==3
            relevant=[r["candidates"][k]["skill"] in r["relevant_skills"] for k in first]
            # Card IDs contain the source trial after the hash, not a query label.
            origin=first[0].split(":",1)[1].rsplit("/",1)[0]
            same=OBJECTS[src[origin]["spec"]]["type"]==OBJECTS[src[q]["spec"]]["type"]
            by_query[q]=dict(relevant_top3=relevant,top1_same_catalog_affordance=same)
        details[name]=by_query
        totals[name]=dict(relevant_slots=sum(sum(r["relevant_top3"]) for r in by_query.values()),
             top3_slots=3*len(by_query),top1_same_catalog_affordance=sum(r["top1_same_catalog_affordance"] for r in by_query.values()),
             queries=len(by_query))
    save(HERE/"evidence"/"retrieval_metrics.json",dict(source_sha256=sha(BANK/"results.json"),totals=totals,
         per_query=details,scope="slot precision@3 and top-1 catalog attribute agreement, not an independent functional affordance annotation"))

if __name__=="__main__":main()
