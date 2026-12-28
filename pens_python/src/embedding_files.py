"""
Esse arquivo contém funções para escrever todos os arquivos pertinentes aos embeddings
gerados a partir da inferência de um pLM para um conjunto de sequências.

São eles:
- Arquivo de embeddings (binário, tem cabeçalho indicando características do arquivo).

- Arquivo de labels identificando accession de cada proteína e sua família.

- Arquivo de metadados.json que idetifica nome do modelo que gerou os embeddings,
  dimensão, quantos vetores tem, tamanho da maior sequência, se foi normalizado ou não,
  e se foi específicado número máximo de sequências por família e random_seed.
"""

import json
import struct
import numpy as np
from pathlib import Path
from sequences import ProteinDataset

HEADER_SIZE_IN_BYTES = 64
FILE_MAGIC_BYTES = b"PENSEMB\0"
FORMAT_VERSION = 1
DATA_TYPE_CODE_FLOAT32 = 0


def write_embeddings_file(
    output_path: Path, embeddings: np.ndarray, is_normalized: bool
) -> None:
    """Grava a matriz de embeddings em um arquivo binário com cabeçalho de 64 bytes.

    O cabeçalho guarda bytes mágicos que identificam:
    - Formato;
    - Versão;
    - Quantidade de vetores;
    - Dimensão;
    - Tipo numérico (float);
    - Se todos os vetores estão normalizados (bool).

    Os bytes restantes até 64 ficam zerados (padding). 64 bytes é múltiplo do tamanho
    de uma linha de cache, para manter os dados alinhados ao mapear o arquivo em memória.

    Todos os números são gravados em little-endian.

    Matrix de embeddings é da forma [Número de sequências][Dimensão do embedding]
    para o ESM2 no conjunto inicial de teste fica 7486 sequências, 480 dimensões,
    cada uma em FP32.
    """
    vector_count = embeddings.shape[0]
    embedding_dimension = embeddings.shape[1]

    header = struct.pack(
        "<8sIQIII",
        FILE_MAGIC_BYTES,
        FORMAT_VERSION,
        vector_count,
        embedding_dimension,
        DATA_TYPE_CODE_FLOAT32,
        1 if is_normalized else 0,
    )
    padding = bytes(HEADER_SIZE_IN_BYTES - len(header))

    with output_path.open("wb") as output_file:
        output_file.write(header)
        output_file.write(padding)
        embeddings.astype("<f4", copy=False).tofile(output_file)


def write_labels_file(output_path: Path, dataset: ProteinDataset) -> None:
    """Grava a tabela de rótulos, uma proteína por linha, na ordem do dataset.

    Cada linha tem o código de acesso e o nome da família, separados por tab. A
    primeira linha é um cabeçalho com os nomes das colunas.
    """
    with output_path.open("w", encoding="utf-8") as output_file:
        output_file.write("accession\tfamily\n")
        for sequence_index in range(len(dataset)):
            accession = dataset.accessions[sequence_index]
            family_index = int(dataset.family_indices[sequence_index])
            family_name = dataset.family_names[family_index]
            output_file.write(f"{accession}\t{family_name}\n")


def write_metadata_file(output_path: Path, metadata: dict) -> None:
    """Grava em JSON os parâmetros usados, para que o experimento seja reproduzível."""
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(metadata, output_file, indent=2, ensure_ascii=False)
