import os, sys, json, time, argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "standard"))


def cmd_build(args):
    from ge_core.llm_engine import LLMEngine
    from ge_utils.doc_loader import DocLoader

    path = os.path.abspath(args.file)
    if not os.path.exists(path):
        print(f"Not found: {path}")
        return
    llm = LLMEngine(model_name=args.model)
    chunks = DocLoader().load_file(path, pdf_engine='precision')
    if not chunks:
        print("No chunks extracted")
        return
    knowledge = []
    for i, chunk in enumerate(chunks):
        prompt = [{"role": "system", "content": "Compress into dense bullet points."},
                  {"role": "user", "content": chunk['content']}]
        try:
            digest = llm.chat(prompt).get('content', '')
            knowledge.append({"index": i, "metadata": chunk['metadata'], "content": digest})
        except Exception as e:
            print(f"Chunk {i+1} error: {e}")
    out = os.path.join(args.output, f"{os.path.splitext(os.path.basename(path))[0]}_knowledge.json")
    os.makedirs(args.output, exist_ok=True)
    with open(out, 'w') as f:
        json.dump({"source": os.path.basename(path), "chunks": knowledge}, f, indent=2)
    print(f"Saved {len(knowledge)} chunks to {os.path.basename(out)}")
    assert os.path.exists(out)


def cmd_bench_quality(args):
    from ge_core.rag_sync import RAGManager
    from ge_core.llm_engine import LLMEngine
    from ge_utils.vision_provider import RAGEvaluator
    import pandas as pd

    eval_path = os.path.abspath(args.eval_file)
    if not os.path.exists(eval_path):
        print(f"Eval file not found: {eval_path}")
        return
    qa_data = _parse_eval(eval_path)
    if not qa_data:
        print("No QA pairs found")
        return

    rag_docs = os.path.abspath(args.rag_docs)
    methods = args.methods.split(",")
    models = args.models.split(",")
    results = []
    evaluator = RAGEvaluator(judge_model=models[0])
    os.makedirs(args.output, exist_ok=True)

    for brain in models:
        engine = LLMEngine(model_name=brain)
        for method in methods:
            sandbox = os.path.join(args.output, f"q_{method}_{brain}")
            os.makedirs(sandbox, exist_ok=True)
            rag = RAGManager(sandbox, args.embedding_model)
            start = time.time()
            for doc_name in qa_data:
                doc = os.path.join(rag_docs, doc_name)
                if os.path.exists(doc):
                    rag.add_document(doc, pdf_engine=method)
            ingest = time.time() - start
            for doc_name, pairs in qa_data.items():
                for pair in pairs[:args.max_q]:
                    ctx = rag.query(pair['q'], k=3)
                    ctx_text = "\n".join(r['content'] for r in ctx)
                    prompt = [{"role": "system", "content": f"Answer based on context.\n\n{ctx_text}"},
                              {"role": "user", "content": pair['q']}]
                    resp = engine.chat(prompt)
                    score = evaluator.score_answer(pair['q'], pair['a'], resp.get('content', ''))
                    results.append({"brain": brain, "method": method, "file": doc_name,
                                    "question": pair['q'], "score": score, "ingest_s": round(ingest, 2)})

    df = pd.DataFrame(results)
    out = os.path.join(args.output, f"quality_{int(time.time())}.csv")
    df.to_csv(out, index=False)
    print(df.groupby(['brain', 'method'])['score'].mean().reset_index())
    print(f"Saved: {os.path.basename(out)}")


def cmd_bench_compare(args):
    from ge_core.rag_sync import RAGManager
    from ge_core.llm_engine import LLMEngine
    import pandas as pd

    engines = args.engines.split(",")
    doc = os.path.abspath(args.file)
    if not os.path.exists(doc):
        print(f"Not found: {doc}")
        return
    llm = LLMEngine(model_name=args.model)
    os.makedirs(args.output, exist_ok=True)
    results = []

    for engine in engines:
        sandbox = os.path.join(args.output, f"cmp_{engine}")
        os.makedirs(sandbox, exist_ok=True)
        for f in ("index.faiss", "chunks_cache.json"):
            p = os.path.join(sandbox, f)
            if os.path.exists(p):
                os.remove(p)
        rag = RAGManager(sandbox, args.embedding_model)
        start = time.time()
        rag.add_document(doc, pdf_engine=engine)
        ingest = time.time() - start
        for q in args.queries.split("|"):
            ctx = rag.query(q, k=3)
            ctx_text = "\n".join(r['content'] for r in ctx)
            prompt = [{"role": "system", "content": f"Context:\n{ctx_text}"},
                      {"role": "user", "content": q}]
            resp = llm.chat(prompt)
            results.append({"engine": engine, "query": q, "ingest_s": round(ingest, 2),
                            "answer": resp.get('content', '')[:200]})

    df = pd.DataFrame(results)
    out = os.path.join(args.output, f"compare_{int(time.time())}.csv")
    df.to_csv(out, index=False)
    print(f"Saved: {os.path.basename(out)}")


def cmd_diagnostic(args):
    from ge_core.rag_sync import RAGManager
    from ge_core.llm_engine import LLMEngine

    doc = os.path.abspath(args.file)
    if not os.path.exists(doc):
        print(f"Not found: {doc}")
        return
    engines = args.engines.split(",")
    llm = LLMEngine(model_name=args.brain)
    os.makedirs(args.output, exist_ok=True)
    results = {}

    for engine in engines:
        sandbox = os.path.join(args.output, f"diag_{engine}")
        os.makedirs(sandbox, exist_ok=True)
        for f in ("index.faiss", "chunks_cache.json"):
            p = os.path.join(sandbox, f)
            if os.path.exists(p):
                os.remove(p)
        rag = RAGManager(sandbox, args.embedding_model)
        rag.add_document(doc, pdf_engine=engine)
        if rag.index.ntotal == 0:
            print(f"Engine {engine}: no chunks indexed")
            continue
        ctx = rag.query(args.query, k=3)
        ctx_text = "\n".join(f"CHUNK {i+1}:\n{r['content']}" for i, r in enumerate(ctx))
        prompt = [{"role": "system", "content": f"Answer based ONLY on context.\n\n{ctx_text}"},
                  {"role": "user", "content": args.query}]
        resp = llm.chat(prompt)
        results[engine] = {"answer": resp.get('content', ''), "chunks": [r['content'] for r in ctx],
                           "num_chunks": len(ctx)}

    for engine, r in results.items():
        print(f"\n=== {engine} ===")
        print(f"Answer: {r['answer'][:200]}")
        print(f"Chunks: {r['num_chunks']}")

    name = f"diag_{os.path.splitext(os.path.basename(doc))[0]}_{int(time.time())}.json"
    out = os.path.join(args.output, name)
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {os.path.basename(out)}")


def cmd_analyze(args):
    import pandas as pd
    df = pd.read_csv(os.path.abspath(args.csv))
    df['score'] = df['score'].fillna(0).astype(int)
    grp = df.groupby(['brain', 'method'])['score'].agg(['mean', 'count']).reset_index()
    grp['accuracy_%'] = (grp['mean'] / 3 * 100).round(2)
    print("\n=== QUALITY SUMMARY ===")
    print(grp.to_string(index=False))
    file_grp = df.groupby(['file', 'method'])['score'].mean().unstack().round(2)
    print("\n=== BY FILE ===")
    print(file_grp.to_string())
    failures = df[df['score'] < 1]
    if not failures.empty:
        print(f"\n=== FAILURES (score < 1): {len(failures)} ===")
        for _, r in failures.head(5).iterrows():
            print(f"  {r['brain']}/{r['method']}: {r['question'][:50]}")


def _parse_eval(path):
    data = {}
    current = None
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line[0].isdigit() and (line.endswith('.pdf') or line.endswith('.csv')):
                current = line.split('. ', 1)[-1].strip()
                data[current] = []
            elif line.startswith('Q:') and current is not None:
                data[current].append({"q": line[2:].strip(), "a": ""})
            elif line.startswith('A:') and data.get(current):
                data[current][-1]["a"] = line[2:].strip()
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="RAG tools: build, benchmark, diagnostic, analyze")
    subs = p.add_subparsers(dest="cmd", required=True)

    bp = subs.add_parser("build", help="Build knowledge from a document")
    bp.add_argument("file", help="Document path")
    bp.add_argument("--model", default="gemma-4-e2b-it")
    bp.add_argument("--output", default=".", help="Output directory")

    bq = subs.add_parser("quality", help="Run quality benchmark")
    bq.add_argument("eval_file", help="Evaluation file with QA pairs")
    bq.add_argument("--rag-docs", default="rag_docs")
    bq.add_argument("--models", default="gemma-4-e2b-it,phi3")
    bq.add_argument("--methods", default="pypdf,precision,vision")
    bq.add_argument("--embedding-model", default="models/all-MiniLM-L6-v2")
    bq.add_argument("--output", default="bench_results")
    bq.add_argument("--max-q", type=int, default=2, help="Max questions per file")

    bc = subs.add_parser("compare", help="Compare extraction engines on one doc")
    bc.add_argument("file", help="Document path")
    bc.add_argument("--queries", default="What is the title?|Who are the authors?")
    bc.add_argument("--engines", default="pypdf,precision")
    bc.add_argument("--model", default="gemma-4-e2b-it")
    bc.add_argument("--embedding-model", default="models/all-MiniLM-L6-v2")
    bc.add_argument("--output", default="bench_results")

    bd = subs.add_parser("diagnostic", help="Side-by-side RAG diagnostic")
    bd.add_argument("file", help="Document path")
    bd.add_argument("query", help="Query to test")
    bd.add_argument("--engines", default="pypdf,precision")
    bd.add_argument("--brain", default="gemma-4-e2b-it")
    bd.add_argument("--embedding-model", default="models/all-MiniLM-L6-v2")
    bd.add_argument("--output", default="bench_results")

    an = subs.add_parser("analyze", help="Analyze benchmark CSV")
    an.add_argument("csv", help="Benchmark CSV path")

    args = p.parse_args()
    if args.cmd == "build":
        cmd_build(args)
    elif args.cmd == "quality":
        cmd_bench_quality(args)
    elif args.cmd == "compare":
        cmd_bench_compare(args)
    elif args.cmd == "diagnostic":
        cmd_diagnostic(args)
    elif args.cmd == "analyze":
        cmd_analyze(args)
