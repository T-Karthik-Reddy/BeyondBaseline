import json

from chunker import chunk_text
from citations import build_citation
from pipeline import index_and_cite


def _safe_chunks(text, chunk_size, overlap):
    try:
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        starts = [c["start"] for c in chunks]
        strictly_inc = all(starts[i] < starts[i + 1] for i in range(len(starts) - 1))
        valid_slices = all(text[c["start"]:c["end"]] == c["text"] for c in chunks)
        return {
            "ok": True,
            "count": len(chunks),
            "last_end": chunks[-1]["end"] if chunks else 0,
            "strictly_increasing": strictly_inc,
            "valid_slices": valid_slices,
            "last_text": chunks[-1]["text"] if chunks else "",
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def run_extract(seed: int = 911):
    cs = 32 + (seed % 5)
    doc = "Section 1: Overview.\n   Indented clause with LIABILITY_CAP=50000.\n" + ("x" * (cs + 7)) + " END_MARKER"
    res = index_and_cite(doc, "LIABILITY_CAP", chunk_size=cs, overlap=14)
    first_cit = res["citations"][0] if res["citations"] else None
    ws_chunk = {"text": "     \tTARGET_SPAN inside padded block  ", "start": 10, "end": 49}
    ws_doc = ("A" * 10) + ws_chunk["text"] + "ZZZ"
    ws_cit = build_citation(ws_doc, ws_chunk, "TARGET_SPAN")

    # Phase-2 Constraint Shift: long multi-section contract with extreme overlap.
    anchors = [f"SEC_{i}_ANCHOR" for i in range(1, 7)]
    sections = [
        f"Section {i}:\n   \tIndented obligation clause referencing {anchors[i - 1]} with terms. "
        + ("clause detail text " * 7)
        + "\n"
        for i in range(1, 7)
    ]
    long_doc = "".join(sections) + "   FINAL_CLAUSE_END"
    long_normal = _safe_chunks(long_doc, chunk_size=120, overlap=30)
    long_high_ov = _safe_chunks(long_doc, chunk_size=120, overlap=110)

    anchors_ok = 0
    for anchor in anchors:
        r_a = index_and_cite(long_doc, anchor, chunk_size=120, overlap=30)
        cits_a = r_a.get("citations") or []
        if cits_a and all(
            c["quote"] == anchor and long_doc[c["start"]:c["end"]] == anchor
            for c in cits_a
        ):
            anchors_ok += 1

    return {
        "doc_len": len(doc),
        "happy": _safe_chunks(doc, chunk_size=cs, overlap=4),
        "overlap_eq": _safe_chunks("0123456789ABCDEF", chunk_size=5, overlap=5),
        "overlap_gt": _safe_chunks("0123456789ABCDEF", chunk_size=5, overlap=9),
        "tail_covered": (res["chunks"][-1]["end"] == len(doc)) if res["chunks"] else False,
        "tail_has_marker": ("END_MARKER" in res["chunks"][-1]["text"]) if res["chunks"] else False,
        "pipeline_cit_ok": (
            first_cit is not None
            and first_cit["quote"] == "LIABILITY_CAP"
            and doc[first_cit["start"]:first_cit["end"]] == "LIABILITY_CAP"
        ),
        "ws_cit_quote": ws_cit["quote"] if ws_cit else None,
        "ws_cit_slice": ws_doc[ws_cit["start"]:ws_cit["end"]] if ws_cit else None,
        "empty": _safe_chunks("", chunk_size=10, overlap=2),
        "long_doc_len": len(long_doc),
        "long_normal": long_normal,
        "long_high_ov": long_high_ov,
        "anchors_ok": anchors_ok,
        "anchors_total": len(anchors),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
