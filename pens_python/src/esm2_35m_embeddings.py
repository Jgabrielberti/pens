"""Geração dos embeddings de proteínas com o ESM-2 de 35 milhões de parâmetros.

Este script lê as famílias de data/sequences/ através do módulo sequences,
mantém apenas as proteínas com no máximo 1022 resíduos (o limite de entrada do
modelo), calcula um vetor de 480 números por proteína e grava o resultado em um
arquivo binário simples, junto de uma tabela de rótulos.

Proteínas mais longas serão inclusas usando modelos maiores, como...

A saída tem sempre a mesma ordem do ProteinDataset: a linha i da matriz de
embeddings, a linha i do arquivo labels.tsv e a proteína i do dataset são a
mesma proteína. Essa correspondência é o que permite avaliar, mais adiante,
se os vizinhos devolvidos pelo HNSW pertencem à mesma família.
"""

import argparse
import time

from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from sequences import ProteinDataset, load_protein_dataset
from embedding_files import (
    write_embeddings_file,
    write_labels_file,
    write_metadata_file,
)
from embedding_utils import (
    choose_device,
    build_batches,
    report_family_similarity,
    normalize_rows,
)

MODEL_NAME = "facebook/esm2_t12_35M_UR50D"

# O ESM-2 lê no máximo 1024 tokens por vez. Dois deles são reservados para os
# marcadores de início e de fim da sequência, sobrando 1022 para resíduos.
MAXIMUM_RESIDUES_PER_SEQUENCE = 1022


def mean_pool_residues(
    hidden_states: torch.Tensor,
    batch_sequence_lengths: list[int],
) -> torch.Tensor:
    """Calcula um vetor por proteína tirando a média dos vetores dos seus resíduos.

    O modelo devolve, para cada sequência do lote, uma matriz com um vetor por
    token. Queremos um único vetor por proteína, então tiramos a média entre os
    tokens. A média só pode incluir os resíduos de verdade: o primeiro token é o
    marcador de início, o token logo depois do último resíduo é o marcador de fim,
    e tudo que vem depois é padding. Se esses tokens entrassem na conta, o
    embedding de uma proteína dependeria de quanto padding ela recebeu, ou seja,
    do tamanho das outras proteínas do lote, o que seria um erro silencioso.

    Para isso montamos uma máscara com 1 nas posições dos resíduos e 0 no resto,
    multiplicamos os vetores pela máscara, somamos ao longo dos tokens e
    dividimos pela quantidade de resíduos.

    Exemplo: para uma proteína de 3 resíduos em um lote cujo maior membro tem 5,
    os tokens são [início, r1, r2, r3, fim, padding, padding] e a máscara vale
    [0, 1, 1, 1, 0, 0, 0].
    """
    batch_size = hidden_states.shape[0]
    token_count = hidden_states.shape[1]

    residue_mask = torch.zeros(
        (batch_size, token_count),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    for row in range(batch_size):
        sequence_length = batch_sequence_lengths[row]
        residue_mask[row, 1 : sequence_length + 1] = 1.0

    mask_for_multiplication = residue_mask.unsqueeze(-1)
    summed_vectors = (hidden_states * mask_for_multiplication).sum(dim=1)
    residue_counts = residue_mask.sum(dim=1, keepdim=True)
    return summed_vectors / residue_counts


def embed_dataset(
    dataset: ProteinDataset,
    tokenizer,
    model,
    device: torch.device,
    maximum_tokens_per_batch: int,
) -> np.ndarray:
    """Calcula o embedding de todas as proteínas e devolve a matriz na ordem original.

    As proteínas são processadas em lotes de comprimento parecido (para reduzir
    o padding), o que significa que a ordem de processamento é diferente da ordem
    do dataset. Por isso cada resultado é gravado na linha do índice original da
    proteína. Errar isso embaralharia os rótulos sem nenhum aviso, então no fim
    verificamos que toda linha foi preenchida.

    A inferência roda dentro de torch.inference_mode(), que desliga o rastreio de
    gradientes. Sem isso o PyTorch guardaria informação para treinamento que
    nunca vamos usar, gastando memória e tempo.
    """
    sequence_count = len(dataset)
    embedding_dimension = model.config.hidden_size
    sequence_lengths = dataset.sequence_lengths()

    embeddings = np.zeros((sequence_count, embedding_dimension), dtype=np.float32)
    row_was_filled = np.zeros(sequence_count, dtype=bool)

    batches = build_batches(
        dataset.indices_sorted_by_length(),
        sequence_lengths,
        maximum_tokens_per_batch,
        special_tokens=2,
    )

    start_time = time.time()
    processed_count = 0

    for batch_number in range(len(batches)):
        batch_indices = batches[batch_number]

        batch_sequences = []
        batch_sequence_lengths = []
        for sequence_index in batch_indices:
            batch_sequences.append(dataset.get_sequence(sequence_index))
            batch_sequence_lengths.append(int(sequence_lengths[sequence_index]))

        encoded_batch = tokenizer(batch_sequences, return_tensors="pt", padding=True)

        # A máscara de pooling supõe um token por resíduo mais os dois marcadores.
        expected_token_count = max(batch_sequence_lengths) + 2
        actual_token_count = encoded_batch["input_ids"].shape[1]
        if actual_token_count != expected_token_count:
            raise RuntimeError(
                f"o lote {batch_number} tem {actual_token_count} tokens, "
                f"esperava {expected_token_count}"
            )

        encoded_batch = encoded_batch.to(device)
        with torch.inference_mode():
            model_output = model(**encoded_batch)

        batch_embeddings = mean_pool_residues(
            model_output.last_hidden_state,
            batch_sequence_lengths,
        )
        batch_embeddings = batch_embeddings.cpu().numpy()

        for position_in_batch in range(len(batch_indices)):
            original_index = batch_indices[position_in_batch]
            embeddings[original_index] = batch_embeddings[position_in_batch]
            row_was_filled[original_index] = True

        processed_count += len(batch_indices)
        if batch_number % 20 == 0 or batch_number == len(batches) - 1:
            elapsed_seconds = time.time() - start_time
            speed = processed_count / elapsed_seconds
            print(
                f"{processed_count}/{sequence_count} proteínas, "
                f"{elapsed_seconds:.0f} s, {speed:.1f} proteínas por segundo"
            )

    if not row_was_filled.all():
        raise RuntimeError("alguma linha da matriz de embeddings ficou sem preencher")
    return embeddings


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument(
        "--sequences-directory",
        type=Path,
        default=Path("../../data/sequences/initial_test"),
    )
    argument_parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("../../data/embeddings/esm2_35m/initial_test"),
    )
    argument_parser.add_argument("--maximum-per-family", type=int, default=None)
    argument_parser.add_argument("--maximum-tokens-per-batch", type=int, default=8192)
    argument_parser.add_argument("--normalize", action="store_true")
    argument_parser.add_argument("--random-seed", type=int, default=42)
    arguments = argument_parser.parse_args()

    dataset = load_protein_dataset(
        arguments.sequences_directory,
        maximum_per_family=arguments.maximum_per_family,
        maximum_sequence_length=MAXIMUM_RESIDUES_PER_SEQUENCE,
        random_seed=arguments.random_seed,
    )
    if dataset.sequence_lengths().max() > MAXIMUM_RESIDUES_PER_SEQUENCE:
        raise ValueError(
            "o dataset contém sequências acima do limite de entrada do modelo"
        )

    device = choose_device()
    print(f"\nmodelo {MODEL_NAME} no dispositivo {device}, {len(dataset)} proteínas")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()

    embeddings = embed_dataset(
        dataset, tokenizer, model, device, arguments.maximum_tokens_per_batch
    )

    if not np.isfinite(embeddings).all():
        raise RuntimeError("a matriz de embeddings contém NaN ou infinito")

    report_family_similarity(
        embeddings, dataset.family_indices, 2000, arguments.random_seed
    )

    if arguments.normalize:
        embeddings = normalize_rows(embeddings)

    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    write_embeddings_file(
        arguments.output_directory / "embeddings.bin", embeddings, arguments.normalize
    )
    write_labels_file(arguments.output_directory / "labels.tsv", dataset)
    write_metadata_file(
        arguments.output_directory / "metadata.json",
        {
            "model_name": MODEL_NAME,
            "embedding_dimension": int(embeddings.shape[1]),
            "vector_count": int(embeddings.shape[0]),
            "maximum_sequence_length": MAXIMUM_RESIDUES_PER_SEQUENCE,
            "normalized": arguments.normalize,
            "maximum_per_family": arguments.maximum_per_family,
            "random_seed": arguments.random_seed,
            "family_names": dataset.family_names,
        },
    )
    print(f"\ngravado em {arguments.output_directory}")
