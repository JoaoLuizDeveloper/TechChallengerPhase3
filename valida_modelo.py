from transformers import AutoTokenizer, AutoModelForQuestionAnswering
import torch, math, re

# ========= Carregamento do modelo =========
tokenizer = AutoTokenizer.from_pretrained("./qa_model_finetuned")
model = AutoModelForQuestionAnswering.from_pretrained("./qa_model_finetuned").eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

def _softmax(xs):
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]

@torch.no_grad()
def predict_qa(
    question: str,
    context: str,
    max_length: int = 384,
    doc_stride: int = 128,
    top_k: int = 20,
    max_answer_len: int = 50,
    n_best: int = 3,
    null_threshold: float | None = None,  # ex.: 0.25 para suprimir respostas fracas
):
    """
    Predição QA robusta:
      - suporta contextos longos (overflow + stride)
      - usa offsets para extrair texto exato do contexto original
      - combina top-k inícios/fins com restrições e calcula 'confiança' relativa
    """
    enc = tokenizer(
        question,
        context,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=False,
    )

    # Metadados por feature
    enc.pop("overflow_to_sample_mapping")  # não usado aqui
    offsets_all = enc.pop("offset_mapping")
    n_feat = enc["input_ids"].shape[0]

    best_candidates = []  # lista global de (score, text, s_char, e_char)

    for i in range(n_feat):
        input_ids = enc["input_ids"][i].to(device)
        attention_mask = enc["attention_mask"][i].to(device)
        outputs = model(input_ids=input_ids.unsqueeze(0), attention_mask=attention_mask.unsqueeze(0))
        start_logits = outputs.start_logits[0].to("cpu")
        end_logits = outputs.end_logits[0].to("cpu")

        # Tokens pertencentes ao CONTEXTO (sequence_ids == 1)
        sequence_ids = enc.encodings[i].sequence_ids
        offsets = offsets_all[i].tolist()
        ctx_tok_idx = [j for j, sid in enumerate(sequence_ids) if sid == 1]
        if not ctx_tok_idx:
            continue

        # top-k restrito ao contexto
        k_s = min(top_k, len(ctx_tok_idx))
        k_e = min(top_k, len(ctx_tok_idx))
        s_scores, s_idx = torch.topk(start_logits[ctx_tok_idx], k_s)
        e_scores, e_idx = torch.topk(end_logits[ctx_tok_idx], k_e)
        s_tok = [ctx_tok_idx[int(ix)] for ix in s_idx]
        e_tok = [ctx_tok_idx[int(ix)] for ix in e_idx]

        # gerar pares válidos (start <= end) e limitar comprimento
        local = []
        for si, st in enumerate(s_tok):
            for ei, et in enumerate(e_tok):
                if et < st:
                    continue
                if (et - st + 1) > max_answer_len:
                    continue
                s_logit = float(s_scores[si]); e_logit = float(e_scores[ei])
                score = s_logit + e_logit
                s_char, _ = offsets[st]
                _, e_char = offsets[et]
                if s_char is None or e_char is None:
                    continue
                text = context[s_char:e_char]
                if not re.search(r"\w", text):  # evita spans vazios
                    continue
                local.append((score, text, s_char, e_char))

        if local:
            # pega vários candidatos fortes deste feature
            local_sorted = sorted(local, key=lambda x: x[0], reverse=True)[:top_k]
            best_candidates.extend(local_sorted)

    if not best_candidates:
        return {
            "best": {"answer": "", "confidence": 0.0, "start_char": -1, "end_char": -1, "score": -1e9},
            "nbest": [],
        }

    # ordena globalmente e calcula confidências relativas
    best_candidates.sort(key=lambda x: x[0], reverse=True)
    scores = [c[0] for c in best_candidates]
    probs = _softmax(scores)

    nbest = []
    for i, (sc, text, s_char, e_char) in enumerate(best_candidates[:n_best]):
        nbest.append({
            "answer": text,
            "confidence": float(probs[i]),
            "start_char": int(s_char),
            "end_char": int(e_char),
            "score": float(sc),
        })

    best = nbest[0]
    # threshold opcional para "no answer"
    if null_threshold is not None and best["confidence"] < null_threshold:
        best = {"answer": "", "confidence": best["confidence"], "start_char": -1, "end_char": -1, "score": best["score"]}

    return {"best": best, "nbest": nbest}

def show_highlight(context: str, s: int, e: int, margin: int = 50):
    """Imprime o contexto com o span entre colchetes [ ... ] para visualização."""
    if s < 0 or e < 0:
        print(context[: 2 * margin] + ("..." if len(context) > 2 * margin else ""))
        return
    a = max(0, s - margin)
    b = min(len(context), e + margin)
    print(context[a:s] + "[" + context[s:e] + "]" + context[e:b] + ("..." if b < len(context) else ""))

# ========= Exemplo de uso =========
if __name__ == "__main__":
    question = "What is The Prophet?"
    context = (
        'In a distant, timeless place, a mysterious prophet walks the sands. '
        'At the moment of his departure, he wishes to offer the people gifts but possesses nothing. '
        'The people gather round, each asks a question of the heart, and the man\'s wisdom is his gift. '
        'It is Gibran\'s gift to us, as well, for Gibran\'s prophet is rivaled in his wisdom only by the founders of the world\'s great religions. '
        'On the most basic topics--marriage, children, friendship, work, pleasure--his words have a power and lucidity that in another era would surely have provoked the description "divinely inspired." '
        'Free of dogma, free of power structures and metaphysics, consider these poetic, moving aphorisms a 20th-century supplement to all sacred traditions--as millions of other readers already have.--Brian Bruya--This text refers to theHardcoveredition.'
    )
    
    out = predict_qa(question, context, n_best=5, top_k=30)

    print("Best:", out["best"])
    print("\nTop-3:")
    for i, cand in enumerate(out["nbest"], 1):
        print(f"{i}) {cand['answer']}  | conf={cand['confidence']:.3f}")
    print("\nHighlight:")
    show_highlight(context, out["best"]["start_char"], out["best"]["end_char"])
