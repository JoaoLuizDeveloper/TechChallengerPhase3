"""
DistilBERT Question Answering Training Script — PARIDADE TOTAL
(Compatível com versões antigas e novas do Transformers/Accelerate)
"""

from __future__ import annotations
import os
import re
import random
import numpy as np
import pandas as pd
import torch

# Exibir item 0 _ Setup / GPU (detecção do dispositivo e CUDA)
print(torch.cuda.is_available(), torch.version.cuda)
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Sem CUDA")

# ==== Patch compat: accelerate antigo sem keep_torch_compile em unwrap_model ====
try:
    import inspect
    from accelerate import Accelerator  # type: ignore
    if 'keep_torch_compile' not in inspect.signature(Accelerator.unwrap_model).parameters:
        _orig_unwrap = Accelerator.unwrap_model
        def _unwrap(self, model, keep_torch_compile=False):
            return _orig_unwrap(self, model)
        Accelerator.unwrap_model = _unwrap
        print("✓ Patched accelerate.Accelerator.unwrap_model para aceitar keep_torch_compile")
except Exception:
    pass

# ==== Transformers / Trainer ====
try:
    from transformers import (
        DistilBertTokenizerFast,
        DistilBertForQuestionAnswering,
        TrainingArguments,
        Trainer,
        default_data_collator,
    )
    print("✓ DistilBertForQuestionAnswering importado com sucesso")
except ImportError:
    from transformers import (
        DistilBertTokenizer as DistilBertTokenizerFast,
        AutoModelForQuestionAnswering,
        TrainingArguments,
        Trainer,
        default_data_collator,
    )
    DistilBertForQuestionAnswering = AutoModelForQuestionAnswering
    print("✓ Usando AutoModelForQuestionAnswering como fallback")

try:
    from datasets import Dataset as HFDataset
    print("✓ datasets importado com sucesso")
except ImportError:
    raise RuntimeError("❌ Módulo 'datasets' não encontrado. Execute: pip install datasets")

# ===== Ambiente =====
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Exibir item 2 _ Verificação de ambiente (checa libs e acesso a modelos)
def check_dependencies() -> bool:
    print("Verificando dependências...")
    try:
        import transformers, datasets, torch as _torch
        print(f"✓ transformers: {transformers.__version__}")
        print(f"✓ datasets: {datasets.__version__}")
        print(f"✓ torch: {_torch.__version__}")
    except Exception as e:
        print("❌ Dependências faltando:", e)
        return False
    try:
        from transformers import AutoTokenizer
        _ = AutoTokenizer.from_pretrained("distilbert-base-uncased-distilled-squad")
        print("✓ Consegue carregar modelos do HuggingFace")
        return True
    except Exception as e:
        print(f"❌ Erro ao baixar modelo de teste: {e}")
        print("Verifique sua conexão e eventuais proxies/firewalls.")
        return False

# ===== Configs de qualidade =====
MAX_CONTEXT_CHARS = 600   # limita o contexto bruto para reduzir truncamento e acelerar
MIN_ANSWER_CHARS  = 20    # mínimo do span
MAX_ANSWER_CHARS  = 200   # máximo do span

# Exibir item 4 _ Tokenização / preparação (dataset + spans reais + tokenizer)
# ===== Dataset com spans reais =====
class QADataset:
    def __init__(self, csv_data: pd.DataFrame):
        self.data: list[dict] = []
        csv_data = csv_data.dropna().reset_index(drop=True)

        for _, row in csv_data.iterrows():
            product_name = str(row['question']).strip()
            raw_desc     = str(row['answer']).strip()
            if not product_name or not raw_desc or product_name.lower() == 'nan' or raw_desc.lower() == 'nan':
                continue

            context = self._clean_html_entities(raw_desc)
            if len(context) > MAX_CONTEXT_CHARS:
                context = context[:MAX_CONTEXT_CHARS].rstrip()

            answer_text, answer_start = self._select_answer_span(context, product_name)
            if answer_start is None or answer_start < 0:
                answer_start = 0
                answer_text = context[: min(MAX_ANSWER_CHARS, max(MIN_ANSWER_CHARS, len(context)))]

            questions = [
                f"What is {product_name}?",
                f"Describe {product_name}",
                f"What are the features of {product_name}?",
                f"Tell me about {product_name}",
            ]
            for q in questions:
                self.data.append({
                    "question": q,
                    "context": context,
                    "answer_text": answer_text,
                    "answer_start": int(answer_start),
                })

    def _clean_html_entities(self, text: str) -> str:
        import html
        text = html.unescape(text)
        text = text.replace('&#8217;', "'").replace('&#8211;', "-").replace('&#8212;', "-")
        return text

    def _select_answer_span(self, context: str, product_name: str):
        """Heurística: 1) frase com o nome; senão 2) primeira frase; clamp de tamanho."""
        sentences = re.split(r"(?<=[\.!?])\s+", context)
        sentences = [s.strip() for s in sentences if s and s.strip()]

        def clamp_len(s: str):
            if len(s) < MIN_ANSWER_CHARS:
                idx = sentences.index(s)
                if idx + 1 < len(sentences):
                    s = (s + " " + sentences[idx+1]).strip()
            if len(s) > MAX_ANSWER_CHARS:
                s = s[:MAX_ANSWER_CHARS]
                s = re.sub(r"\s+\S*$", "", s).strip()
            return s

        for sent in sentences:
            if product_name.lower() in sent.lower():
                span = clamp_len(sent); pos = context.find(span)
                if pos != -1: return span, pos
        if sentences:
            span = clamp_len(sentences[0]); pos = context.find(span)
            if pos != -1: return span, pos
        span = context[: min(MAX_ANSWER_CHARS, len(context))]
        return span, context.find(span)

    def get_data(self) -> list[dict]:
        return self.data

# ===== Pré-processamento/tokenização =====
def prepare_train_features(examples, tokenizer, max_length=384):
    tokenized_examples = tokenizer(
        examples["question"], examples["context"],
        truncation=True, max_length=max_length,
        stride=128, return_overflowing_tokens=True,
        return_offsets_mapping=True, padding="max_length",
    )
    sample_mapping = tokenized_examples.pop("overflow_to_sample_mapping")
    offset_mapping = tokenized_examples.pop("offset_mapping")

    tokenized_examples["start_positions"] = []
    tokenized_examples["end_positions"]   = []

    for i, offsets in enumerate(offset_mapping):
        input_ids = tokenized_examples["input_ids"][i]
        cls_index = input_ids.index(tokenizer.cls_token_id)

        sample_index = sample_mapping[i]
        answer = examples["answer_text"][sample_index]
        start_char = int(examples["answer_start"][sample_index])
        end_char   = start_char + len(answer)

        sequence_ids = tokenized_examples.sequence_ids(i)
        token_start_index = 0
        while sequence_ids[token_start_index] != 1:
            token_start_index += 1
        token_end_index = len(input_ids) - 1
        while sequence_ids[token_end_index] != 1:
            token_end_index -= 1

        if not (offsets[token_start_index][0] <= start_char and offsets[token_end_index][1] >= end_char):
            tokenized_examples["start_positions"].append(cls_index)
            tokenized_examples["end_positions"].append(cls_index)
        else:
            while token_start_index < len(offsets) and offsets[token_start_index][0] < start_char:
                token_start_index += 1
            while offsets[token_end_index][1] > end_char:
                token_end_index -= 1
            tokenized_examples["start_positions"].append(token_start_index)
            tokenized_examples["end_positions"].append(token_end_index)

    return tokenized_examples

# ===== Métricas =====
def compute_metrics(eval_predictions):
    if hasattr(eval_predictions, "predictions") and hasattr(eval_predictions, "label_ids"):
        predictions = eval_predictions.predictions
        labels      = eval_predictions.label_ids
    else:
        predictions, labels = eval_predictions

    if isinstance(predictions, (list, tuple)) and len(predictions) == 2:
        start_predictions, end_predictions = predictions
    else:
        start_predictions = predictions[..., 0]
        end_predictions   = predictions[..., 1]

    if isinstance(labels, (list, tuple)) and len(labels) == 2:
        start_labels, end_labels = labels
    else:
        start_labels, end_labels = labels

    start_acc = np.mean(np.argmax(start_predictions, axis=1) == start_labels)
    end_acc   = np.mean(np.argmax(end_predictions,   axis=1) == end_labels)
    return {
        "start_accuracy": float(start_acc),
        "end_accuracy":   float(end_acc),
        "overall_accuracy": float((start_acc + end_acc)/2),
    }

# Exibir item 6 _ Hiperparâmetros (TrainingArguments)
# ===== TrainingArguments com melhorias de memória =====
def build_training_args():
    # batch dinâmico: GPUs com <=4.5 GB usam 2 (+ acumulação), senão 8
    bs = 8
    if torch.cuda.is_available():
        try:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if vram_gb <= 4.5:
                bs = 2
        except Exception:
            pass

    base_kwargs = dict(
        output_dir="./results",
        learning_rate=2e-5,
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=bs,
        num_train_epochs=3,
        weight_decay=0.01,
        logging_steps=100,
        warmup_steps=500,
        gradient_accumulation_steps=(4 if bs == 2 else 1),  # mantém batch efetivo ~8 com VRAM baixa
    )
    try:
        if not torch.cuda.is_available():
            base_kwargs["dataloader_pin_memory"] = False
        else:
            base_kwargs["fp16"] = True
    except Exception:
        pass

    # API moderna
    try:
        return TrainingArguments(
            **base_kwargs,
            evaluation_strategy="steps",
            eval_steps=500,
            save_strategy="steps",
            save_steps=1000,
            load_best_model_at_end=True,
            metric_for_best_model="overall_accuracy",
            greater_is_better=True,
        )
    except TypeError as e:
        print(f"⚠️ TrainingArguments (moderno) não suportado: {e}")
        print("→ Tentando fallback 1 (sem evaluation_strategy/evaluate_during_training)...")
        try:
            return TrainingArguments(
                **{k: v for k, v in base_kwargs.items() if k != "fp16"},
                save_steps=1000,
            )
        except TypeError as e1:
            print(f"⚠️ TrainingArguments (fallback 1) rejeitou args: {e1}")
            print("→ Usando fallback mínimo...")
            minimal = dict(
                output_dir="./results",
                per_device_train_batch_size=base_kwargs["per_device_train_batch_size"],
                per_device_eval_batch_size=base_kwargs["per_device_eval_batch_size"],
                num_train_epochs=3,
                logging_steps=100,
                gradient_accumulation_steps=base_kwargs["gradient_accumulation_steps"],
            )
            if not torch.cuda.is_available():
                minimal["dataloader_pin_memory"] = False
            return TrainingArguments(**minimal)

# Exibir item 3 _ Carregamento do CSV e split 80/20
# ===== CSV & limpeza =====
def load_and_validate_csv(file_path: str) -> pd.DataFrame:
    try_encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
    df = None
    for enc in try_encodings:
        try:
            df = pd.read_csv(file_path, encoding=enc)
            print(f"✓ CSV carregado com encoding: {enc}")
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise ValueError("Não foi possível carregar o CSV com os encodings padrão")

    required = ['question', 'answer']
    if not all(c in df.columns for c in required):
        cols = list(df.columns)
        print(f"Colunas encontradas: {cols}")
        if len(cols) >= 2:
            print(f"Mapeando automaticamente: {cols[0]} → question, {cols[1]} → answer")
            df = df.rename(columns={cols[0]: 'question', cols[1]: 'answer'})
        else:
            raise ValueError("CSV precisa ter ao menos 2 colunas")

    orig = len(df)
    df = df.dropna(subset=['question', 'answer']).reset_index(drop=True)
    df['question'] = df['question'].astype(str).str.strip()
    df['answer']   = df['answer'].astype(str).str.strip()
    df = df[(df['question']!='') & (df['answer']!='') & (df['question'].str.lower()!='nan') & (df['answer'].str.lower()!='nan')]
    print(f"✓ Dados limpos: {len(df)} linhas (era {orig})")
    if len(df)==0:
        raise ValueError("Nenhuma linha válida após limpeza")
    return df

def validate_and_clean_data(qa_data: list[dict]) -> list[dict]:
    cleaned: list[dict] = []
    for it in qa_data:
        if not all(k in it for k in ['question','context','answer_text','answer_start']):
            print(f"⚠️ Item incompleto ignorado: {list(it.keys())}")
            continue
        try:
            q = str(it['question']).strip()
            c = str(it['context']).strip()
            a = str(it['answer_text']).strip()
            s = int(it['answer_start'])
            if not q or not c or not a:
                print("⚠️ Item com campos vazios ignorado")
                continue
            if s < 0:
                s = 0
            cleaned.append({'question':q,'context':c,'answer_text':a,'answer_start':s})
        except Exception as e:
            print(f"⚠️ Erro ao processar item: {e}")
            continue
    print(f"✓ {len(cleaned)} itens válidos de {len(qa_data)} originais")
    return cleaned

# ===== Treino =====
def train_qa_model(resume: bool = False):
    # Exibir item 2 _ Verificação de ambiente (mensagem de palco antes de carregar)
    print("Carregando dados...")
    df = load_and_validate_csv('produtos_qa.csv')

    print(f"Dados originais carregados: {len(df)} linhas")
    print("Primeiras linhas:")
    print(df.head())
    print("\nVerificando valores nulos:")
    print(df.isnull().sum())

    # Exibir item 4 _ Tokenização / preparação (explicação do pipeline)
    qa_dataset = QADataset(df)
    qa_data = validate_and_clean_data(qa_dataset.get_data())
    if not qa_data:
        raise ValueError("❌ Nenhum dado válido depois da limpeza")

    random.seed(42)
    random.shuffle(qa_data)

    split_idx  = max(1, int(0.8 * len(qa_data)))
    train_data = qa_data[:split_idx]
    val_data   = qa_data[split_idx:]
    print(f"Dados de treino: {len(train_data)} | validação: {len(val_data)}")

    print("Convertendo dados para HuggingFace Dataset...")
    train_raw_dataset = HFDataset.from_list(train_data)
    val_raw_dataset   = HFDataset.from_list(val_data)
    print("✓ Datasets criados com sucesso")

    # Exibir item 5 _ Modelo escolhido: DistilBERT (e fallback)
    print("Carregando modelo e tokenizer...")
    model_name = "distilbert-base-cased-distilled-squad"
    try:
        tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)
        model     = DistilBertForQuestionAnswering.from_pretrained(model_name)
        print(f"✓ Modelo {model_name} carregado com sucesso")
    except Exception as e:
        print(f"⚠️ Falha com {model_name}: {e}\n→ Tentando alternativo...")
        from transformers import AutoTokenizer, AutoModelForQuestionAnswering
        model_name = "distilbert-base-uncased-distilled-squad"
        tokenizer  = AutoTokenizer.from_pretrained(model_name)
        model      = AutoModelForQuestionAnswering.from_pretrained(model_name)
        print(f"✓ Modelo alternativo {model_name} carregado com sucesso")

    # >>> Reduz pico de VRAM quando possível
    if torch.cuda.is_available() and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        print("✓ Gradient Checkpointing habilitado")

    print("Preprocessando dados...")
    train_dataset = train_raw_dataset.map(
        lambda x: prepare_train_features(x, tokenizer),
        batched=True,
        remove_columns=train_raw_dataset.column_names,
    )
    val_dataset = val_raw_dataset.map(
        lambda x: prepare_train_features(x, tokenizer),
        batched=True,
        remove_columns=val_raw_dataset.column_names,
    )

    # Exibir item 6 _ Hiperparâmetros (TrainingArguments)
    training_args = build_training_args()

    # Exibir item 7 _ Trainer (loop de treino)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics,
    )

    print("Iniciando treinamento...")
    if resume:
        ckpt_dir = training_args.output_dir
        if os.path.isdir(ckpt_dir):
            try:
                trainer.train(resume_from_checkpoint=True)
            except TypeError:
                trainer.train()
        else:
            trainer.train()
    else:
        trainer.train()

    # Se a estratégia automática não estiver ativa, faz avaliação manual
    try:
        if not hasattr(training_args, "evaluation_strategy") or getattr(training_args, "evaluation_strategy", None) in (None, "no"):
            print("\nExecutando avaliação manual pós-treino...")
            metrics = trainer.evaluate()
            print(f"Metrics: {metrics}")
    except Exception as e:
        print(f"⚠️ Avaliação manual indisponível: {e}")

    # Exibir item 8 _ Resultados e salvamento
    print("Salvando modelo...")
    trainer.save_model("./qa_model_finetuned")
    tokenizer.save_pretrained("./qa_model_finetuned")
    return model, tokenizer, val_raw_dataset

# Exibir item 8 (cont.) _ Teste rápido de inferência com 3 exemplos
# ===== Teste com N amostras =====
def test_model_n(model, tokenizer, val_raw_dataset, n: int = 3, seed: int = 42):
    """Mostra n previsões aleatórias do conjunto de validação bruto."""
    if len(val_raw_dataset) == 0:
        print("⚠️ Validação vazia; nada para testar.")
        return

    model.eval()
    device = next(model.parameters()).device  # cuda ou cpu

    random.seed(seed)
    n = min(n, len(val_raw_dataset))
    idxs = random.sample(range(len(val_raw_dataset)), n)

    print(f"\nTestando modelo em {n} amostras da validação...")
    for k, idx in enumerate(idxs, start=1):
        sample = val_raw_dataset[idx]
        question = sample["question"]
        context  = sample["context"]
        gold     = sample.get("answer_text", "")

        # tokeniza no CPU e move para o mesmo device do modelo
        enc = tokenizer(question, context, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        start = int(torch.argmax(outputs.start_logits))
        end   = int(torch.argmax(outputs.end_logits)) + 1

        # reconstrói texto usando ids no CPU
        input_ids_cpu = inputs["input_ids"][0].detach().to("cpu")
        tokens = tokenizer.convert_ids_to_tokens(input_ids_cpu[start:end])
        pred = tokenizer.convert_tokens_to_string(tokens)

        print(f"\n--- Sample {k}/{n} ---")
        print(f"Question: {question}")
        print(f"Context:  {context[:200]}{'...' if len(context)>200 else ''}")
        print(f"Pred:     {pred}")
        if gold:
            print(f"Gold:     {gold}")

# ===== Main =====
if __name__ == "__main__":
    if not check_dependencies():
        print("\n❌ Dependências não ok. Veja instruções no topo.")
        raise SystemExit(1)

    model, tokenizer, val_ds = train_qa_model(resume=False)
    test_model_n(model, tokenizer, val_ds, n=3)

    print("\nTreinamento concluído! Modelo salvo em './qa_model_finetuned'")
