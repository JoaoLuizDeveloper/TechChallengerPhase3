Fine-tuning DistilBERT para Question Answering
📌 Visão Geral

Este projeto realiza o fine-tuning do modelo DistilBERT-base-cased-distilled-squad para tarefas de Question Answering (QA), adaptado para o domínio de produtos comerciais.
O modelo transforma descrições de produtos em um sistema capaz de responder perguntas como “O que é [nome do produto]?” ou “Quais as características de [produto]?”

documentacao_completa

.

🗂️ Pipeline do Projeto

Extração de Dados
Dataset original: LF-Amazon-1.3M
Script extract_data.py processa o arquivo trn.json e gera o dataset produtos_qa.csv no formato QA (pergunta, contexto, resposta)
documentacao_completa

.

Fine-tuning

Modelo base: distilbert-base-cased-distilled-squad
Tokenização com DistilBertTokenizerFast
Treinamento com AdamW, learning rate 2e-5, batch size 8, por 3 épocas
documentacao_completa

.

Validação

Script valida_modelo.py avalia o modelo em métricas de start accuracy, end accuracy e overall accuracy (esperado entre 82–92%)
documentacao_completa

.

Uso do Modelo

Carregamento via transformers (Hugging Face)
Predições feitas a partir de perguntas e descrições de produtos
Exemplo prático incluído no código
documentacao_completa

.

⚙️ Tecnologias
Python 3.7+
PyTorch
Hugging Face Transformers & Datasets
Pandas / Numpy

🚀 Instruções Rápidas
# Instalar dependências
pip install -r requirements.txt

# Gerar dataset processado
python extract_data.py

# Treinar modelo
python fine_tuning.py

# Validar modelo
python valida_modelo.py

📊 Resultados Esperados

Start Accuracy: 85–95%
End Accuracy: 80–90%
Overall Accuracy: 82–92%