import math

from paperpal.metrics import retrieval_metrics

EV = [{"paper_id": "p1", "pages": [3]}, {"paper_id": "p2", "pages": [7]}]


def m(pid, pages):
    return {"paper_id": pid, "pages": pages}


def test_recall_mrr_ndcg():
    metas = [m("p9", [1]), m("p1", [2, 3]), m("p1", [3]), m("p2", [7])]
    r = retrieval_metrics(metas, EV)
    assert r["recall@5"] == 1.0
    assert r["mrr"] == 0.5
    # gains at ranks 2 and 4 (rank 3 is a duplicate of evidence already covered)
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert math.isclose(r["ndcg@10"], dcg / idcg)


def test_nothing_found():
    r = retrieval_metrics([m("p9", [1])], EV)
    assert r == {"recall@5": 0.0, "recall@10": 0.0, "mrr": 0.0, "ndcg@10": 0.0}
