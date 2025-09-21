# Fine-tuning do DistilBERT para Question Answering
## Documentação Técnica Completa (versão revisada, sem trechos de código)

### Índice
1. Visão Geral do Projeto
2. Preparação e Seleção do Dataset
3. Arquitetura e Configuração do Modelo
4. Processo de Fine-tuning
5. Parâmetros e Configurações
6. Avaliação e Métricas
7. Instruções de Uso
8. Considerações e Limitações
9. Validação de Inferência (pós-treino)
10. Conclusão

---

## 1. Visão Geral do Projeto

### 1.1 Objetivo
Realizar fine-tuning do modelo DistilBERT-base-cased-distilled-squad para Question Answering (QA) sobre um conjunto próprio de produtos e descrições. A versão revisada melhora a qualidade dos rótulos de treinamento ao usar respostas como trechos reais dentro do contexto e torna o pipeline mais robusto em CPU e GPU.

### 1.2 Motivação
O DistilBERT já é pré-treinado em SQuAD, mas precisa de adaptação ao domínio de e-commerce. O projeto transforma descrições de produtos em um sistema de QA que retorna respostas curtas, pontuais e coerentes com o texto.

### 1.3 Tecnologias Utilizadas
Transformers (Hugging Face), Datasets (Hugging Face), PyTorch (CPU/GPU com FP16 quando disponível) e Python 3.8+.

---

## 2. Preparação e Seleção do Dataset

### 2.1 Origem dos Dados
Baseado no LF-Amazon-1.3M (produtos Amazon). Um processo de extração mapeia o campo title para question e content para answer, filtrando textos inválidos e limpando entidades HTML. O resultado é o arquivo produtos_qa.csv.

### 2.2 Estrutura do Dataset Processado
Arquivo CSV em UTF-8, com duas colunas: question (nome ou título do produto) e answer (descrição limpa). É um subconjunto consistente e pronto para QA.

### 2.3 Transformação para QA (versão revisada)
1) Geração de quatro variações de pergunta por item: “What is …?”, “Describe …”, “What are the features of …?”, “Tell me about …”.
2) Contexto: a descrição do produto (com limite de 600 caracteres para reduzir truncamento e acelerar).
3) Resposta como trecho real (span): subtrecho do contexto escolhido por heurística. Preferência por frase contendo o nome do produto; se não houver, a primeira frase. O tamanho do trecho é limitado entre 20 e 200 caracteres. O índice inicial é calculado buscando o trecho dentro do contexto.
4) Limpeza: decodificação de entidades HTML e normalizações simples.

Comparação com a versão antiga: antes a resposta era a descrição completa com início no índice zero; agora é um trecho curto e localizado, o que melhora o sinal de treino e a qualidade das predições.

### 2.4 Divisão do Dataset
Embaralhamento com semente 42 e separação 80% para treino e 20% para validação. Conversão para o formato de datasets do Hugging Face com offsets e suporte a textos longos via overflow.

---

## 3. Arquitetura e Configuração do Modelo

### 3.1 Modelo Base e Fallbacks
Modelo principal: distilbert-base-cased-distilled-squad. Caso falhe, há fallback automático para distilbert-base-uncased-distilled-squad usando componentes genéricos. Isso garante continuidade mesmo em ambientes com restrições.

### 3.2 Ajustes de Robustez
Compatibilidade com versões antigas do Accelerate por meio de correção na assinatura de unwrap_model (quando necessário). TrainingArguments com estratégia de fallback: tentativa primeiro da API moderna e, se não suportada, passagem para configurações compatíveis e avaliação manual ao final do treino.

### 3.3 Tokenização
Uso de janela de 384 tokens com stride 128, truncamento e offsets de caracteres para converter posições de resposta no texto em posições de tokens. Overflow para contextos longos garante cobertura do conteúdo mesmo quando há cortes.

---

## 4. Processo de Fine-tuning

### 4.1 Preparação dos Features
Para cada par (pergunta, contexto), aplica-se tokenização com overflow e offsets. As posições inicial e final da resposta são convertidas de caracteres para tokens. Quando a resposta não cabe no fragmento, aquele fragmento recebe marcação de sem resposta.

### 4.2 Estratégia de Treino e Memória
Gradient Checkpointing ativo em GPU para reduzir pico de memória. Tamanho de batch dinâmico: GPUs até cerca de 4,5 GB usam batch 2 com acumulação de gradiente para batch efetivo próximo de 8; GPUs com mais VRAM usam batch 8. FP16 habilitado em GPU para acelerar e economizar memória. Em CPU, pin memory é desativado para evitar overhead.

### 4.3 Salvamento e Reprodutibilidade
O modelo e o tokenizer são salvos em ./qa_model_finetuned. Ao executar novamente o treinamento no mesmo diretório, o conteúdo é sobrescrito; use diretórios com carimbo de data para versionar.

---

## 5. Parâmetros e Configurações

Parâmetros padrão e recomendações:
• Taxa de aprendizado: 2e-5 (ajuste estável para modelos BERT-like).  
• Épocas: 3 (bom equilíbrio entre adaptação e risco de overfitting).  
• Janela de tokens: 384 (compromisso entre cobertura de contexto e custo).  
• Stride: 128 (sobreposição entre janelas).  
• Weight decay: 0,01 (regularização).  
• Warmup steps: 500 (estabilização do otimizador).  
• Batch por dispositivo: 2 a 8, conforme VRAM.  
• FP16: habilitado automaticamente em GPU.  
• Avaliação: automática quando a API suporta; caso contrário, avaliação manual ao final.  
• Checkpoints: espaçados para reduzir custo de I/O em máquinas com disco mais lento.

---

## 6. Avaliação e Métricas

### 6.1 Métricas
Start accuracy, end accuracy e overall accuracy (média das duas). Essas métricas medem a precisão de apontar corretamente o token inicial e final do trecho de resposta.

### 6.2 Monitoramento
Registros periódicos durante o treino. Avaliação em etapas quando disponível; se não, é feita uma avaliação completa ao final do treinamento.

### 6.3 Resultados Práticos (amostra de execução real)
Com GPU (GeForce GTX 1650, CUDA 12.1): cerca de 4 minutos e 39 segundos de treino e aproximadamente 6 segundos de avaliação.  
Com CPU: cerca de 31 minutos e 41 segundos para o mesmo conjunto.  
Exemplo de métricas de validação observadas: start ≈ 0,971, end ≈ 0,804 e overall ≈ 0,888.  
Observação: tempos e métricas variam por hardware e tamanho do dataset.

---

## 7. Instruções de Uso

• Ter Python e as bibliotecas instaladas (Transformers, Datasets, PyTorch e Accelerate).  
• Preparar o arquivo produtos_qa.csv no mesmo diretório do script de treinamento, com duas colunas: question e answer (título e descrição do produto).  
• Executar o script de fine-tuning. Ele valida dependências, carrega e limpa o CSV, gera trechos de resposta reais, separa treino/validação, treina, avalia e salva o resultado em ./qa_model_finetuned.  
• Para versionamento, altere a pasta de saída a cada novo treino.

---

## 8. Considerações e Limitações

• A janela de contexto de 384 tokens pode truncar descrições muito longas, embora o stride e o corte a 600 caracteres mitiguem o problema.  
• A heurística de seleção de trecho de resposta é simples; em alguns casos, pode não capturar a melhor frase possível.  
• As métricas de posição são úteis, mas podem ser complementadas por métricas estilo SQuAD (F1/Exact Match) para avaliações mais rigorosas.  
• Ao repetir o treinamento no mesmo diretório, o conteúdo anterior é sobrescrito.

---

## 9. Validação de Inferência (pós-treino)

Validador robusto que aceita contextos longos com overflow, retorna a resposta textual, a confiança (conversão de escores para probabilidades) e os índices de caracteres do trecho no contexto. Suporta CPU e GPU e funciona bem para demonstrações práticas. Em apresentações, é possível exibir também o top-k de respostas candidatas e destacar visualmente o trecho no texto.

Exemplo de saída real observada: resposta correta destacada e confiança próxima de 0,94 no primeiro candidato, com alternativas de menor confiança listadas em seguida.

---

## 10. Conclusão

A versão revisada mantém o pipeline completo do projeto e adiciona melhorias relevantes: respostas como trechos reais, limitação de contexto com stride, otimizações para GPU (incluindo FP16 e gradient checkpointing), fallbacks de compatibilidade entre versões, e um validador de inferência robusto. Na prática, isso reduziu significativamente o tempo de treinamento em GPU e produziu métricas consistentes no conjunto de validação, deixando o sistema pronto para demonstrações e uso aplicado em QA de produtos.
