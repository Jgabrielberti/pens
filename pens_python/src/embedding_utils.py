"""
Esse arquivo contém funções genéricas que serão usadas para qualquer
criação de embeddings de qualquer pLM usado nos experimentos.

Ele contém funções para: 
- Detectar o melhor hardware para os cálculos do pytorch;

- Separar o arquivo .fasta de sequências em batches juntando sequências de tamanho menor,
  para termos batches de tamanho similar para processar; 

- Normalizar os embeddings, para depois na busca deles, ser necessário apenas calcular produto interno; 

- Teste de sanidade para mostrar se a similaridade de cosseno de embeddings da mesma família é 
  maior que de embeddings de outras famílias.
"""

import numpy as np
import torch
import random


def choose_device() -> torch.device:
    """Escolhe o melhor dispositivo de cálculo disponível nesta máquina.

    Prefere a placa de vídeo NVIDIA (cuda), depois a GPU dos Macs (mps) e, na
    falta delas, o processador comum.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_batches(
    sorted_indices: np.ndarray,
    sequence_lengths: np.ndarray,
    maximum_tokens_per_batch: int,
    special_tokens: int,
) -> list[list[int]]:
    """Agrupa as sequências em lotes limitados por quantidade de tokens.

    Recebe os índices já ordenados do menor para o maior comprimento e vai
    enchendo o lote atual enquanto o total de tokens, contando o padding, não
    passar do orçamento. Como o modelo exige que todas as sequências de um lote
    tenham o mesmo tamanho, o custo de um lote é a quantidade de sequências vezes
    o comprimento da maior delas (mais os dois marcadores especiais). Limitar
    esse produto, em vez de usar um número fixo de sequências, mantém o uso de
    memória parecido entre os lotes: sobram muitas sequências curtas por lote e
    poucas longas.

    Exemplo: com orçamento de 1000 tokens, sequências de 98 resíduos cabem 10 por
    lote, porque cada uma ocupa 100 tokens, enquanto sequências de 498 resíduos
    cabem apenas 2 por lote.
    """
    batches = []
    current_batch = []

    for position in range(len(sorted_indices)):
        sequence_index = int(sorted_indices[position])
        sequence_length = int(sequence_lengths[sequence_index])

        # A ordenação é crescente, então a sequência atual é a maior do lote.
        tokens_if_added = (len(current_batch) + 1) * (sequence_length + special_tokens)
        if len(current_batch) > 0 and tokens_if_added > maximum_tokens_per_batch:
            batches.append(current_batch)
            current_batch = []

        current_batch.append(sequence_index)

    if len(current_batch) > 0:
        batches.append(current_batch)

    return batches

def normalize_rows(embeddings: np.ndarray) -> np.ndarray:
    """Devolve uma cópia da matriz com cada linha dividida pela sua própria norma.

    Depois da normalização todos os vetores têm comprimento 1. Nesse caso o
    cosseno entre dois vetores é igual ao produto interno entre eles, e a
    distância euclidiana ao quadrado vale 2 menos 2 vezes o cosseno, então as
    três medidas produzem o mesmo ranking de vizinhos. Isso simplifica o código
    de distância do lado Rust, que só precisa implementar o produto interno.
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / norms


def report_family_similarity(
    embeddings: np.ndarray,
    family_indices: np.ndarray,
    pair_count: int,
    random_seed: int,
) -> None:
    """Imprime o cosseno médio entre pares da mesma família e de famílias diferentes.

    É um teste de sanidade barato: se os embeddings carregam alguma informação
    sobre a família, a similaridade média entre proteínas da mesma família deve
    ser claramente maior do que entre proteínas de famílias diferentes. Se os
    dois valores saírem quase iguais, algo deu errado, como uma linha fora de
    ordem, um erro na média ou o uso do modelo errado. O teste normaliza uma
    cópia da matriz para que o produto interno seja o cosseno.
    """
    random_generator = random.Random(random_seed)
    normalized = normalize_rows(embeddings)
    sequence_count = embeddings.shape[0]
    family_count = int(family_indices.max()) + 1

    indices_by_family = []
    for family_index in range(family_count):
        indices_by_family.append(np.flatnonzero(family_indices == family_index))

    same_family_total = 0.0
    same_family_pairs = 0
    different_family_total = 0.0
    different_family_pairs = 0

    for _ in range(pair_count):
        first_index = random_generator.randrange(sequence_count)
        first_family = int(family_indices[first_index])
        family_members = indices_by_family[first_family]
        second_index = int(family_members[random_generator.randrange(len(family_members))])
        if second_index != first_index:
            same_family_total += float(np.dot(normalized[first_index], normalized[second_index]))
            same_family_pairs += 1

        third_index = random_generator.randrange(sequence_count)
        if int(family_indices[third_index]) != first_family:
            different_family_total += float(np.dot(normalized[first_index], normalized[third_index]))
            different_family_pairs += 1

    print(f"cosseno médio, mesma família:       {same_family_total / same_family_pairs:.3f}")
    print(f"cosseno médio, famílias diferentes: {different_family_total / different_family_pairs:.3f}")