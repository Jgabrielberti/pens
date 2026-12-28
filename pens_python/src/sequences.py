"""Leitura dos arquivos FASTA de data/sequences/ para um buffer contíguo de resíduos.

Cada arquivo FASTA do diretório representa uma família de proteínas, e o nome do
arquivo (sem extensão) vira o rótulo da família. O resultado da leitura é um
ProteinDataset, que guarda todas as sequências coladas uma atrás da outra em um
único bloco de memória, em vez de milhões de strings pequenas e separadas.
"""

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass
class ProteinRecord:
    """Uma proteína lida do FASTA, ainda como objeto individual.

    Existe apenas durante a leitura, enquanto não sabemos quantas proteínas
    serão mantidas. Depois da deduplicação, os registros são copiados para o
    formato compacto do ProteinDataset.
    """

    accession: str
    family_index: int
    sequence: str


@dataclass
class ProteinDataset:
    """Todas as sequências do conjunto de dados em um buffer contíguo.

    As sequências são concatenadas em um único bloco de bytes chamado
    residues, e o vetor sequence_offsets diz onde cada uma começa: a sequência
    de índice i ocupa as posições de sequence_offsets[i] até
    sequence_offsets[i + 1] dentro de residues. Esse formato evita milhões de
    pequenas alocações, usa pouca memória e é o mesmo princípio que usaremos
    para guardar os embeddings no lado Rust, o que deixa a correspondência entre
    os dois lados fácil de entender.

    Exemplo: com as sequências "MKV" e "AG", residues vale b"MKVAG" e
    sequence_offsets vale [0, 3, 5]. A sequência 1 vai da posição 3 até a 5.

    O vetor family_indices usa um byte por proteína, então comporta no máximo
    256 famílias.
    """

    accessions: list[str]
    family_names: list[str]
    family_indices: np.ndarray
    sequence_offsets: np.ndarray
    residues: bytes

    def __len__(self) -> int:
        return len(self.accessions)

    def sequence_lengths(self) -> np.ndarray:
        """Comprimento de cada sequência, calculado pela diferença entre offsets consecutivos."""
        return np.diff(self.sequence_offsets)

    def get_sequence(self, sequence_index: int) -> str:
        """Devolve o texto da sequência de índice dado."""
        start = self.sequence_offsets[sequence_index]
        end = self.sequence_offsets[sequence_index + 1]
        return self.residues[start:end].decode("ascii")

    def indices_sorted_by_length(self) -> np.ndarray:
        """Índices das sequências da menor para a maior.

        Serve para montar lotes de inferência com comprimentos parecidos. O
        modelo exige que todas as sequências de um lote tenham o mesmo tamanho,
        então as mais curtas são preenchidas com padding até o tamanho da mais
        longa, e esse padding é trabalho jogado fora. Ordenar antes reduz o
        desperdício de forma drástica.
        """
        return np.argsort(self.sequence_lengths(), kind="stable")


def extract_accession(header_line: str) -> str:
    """Extrai o código de acesso da linha de cabeçalho de um FASTA do UniProt.

    O UniProt escreve cabeçalhos no formato ">sp|P12345|NOME_HUMAN descrição",
    em que o campo do meio é o código único da proteína. Esse código é usado
    como identificador em todo o projeto. Se o cabeçalho não seguir o
    formato esperado, usamos a primeira palavra como identificador.

    Exemplo: ">sp|P12345|KINA_HUMAN Protein kinase" produz "P12345".
    """
    first_word = header_line[1:].split(None, 1)[0]
    pieces = first_word.split("|")
    if len(pieces) == 3:
        return pieces[1]
    return first_word


def read_fasta_records(fasta_path: Path) -> Iterator[tuple[str, str]]:
    """Lê um FASTA e entrega uma proteína por vez, como (acessão, sequência).

    A palavra yield transforma esta função em um gerador: em vez de montar a
    lista completa em memória, ela devolve cada proteína assim que a termina de
    ler e só então continua de onde parou. Isso importa porque um único arquivo
    de família pode ter mais de um milhão de proteínas, e queremos decidir quais
    manter sem carregar tudo antes.

    No formato FASTA, uma linha que começa com ">" abre uma nova proteína, e as
    linhas seguintes são pedaços da sequência dela, que precisam ser colados.
    """
    current_accession = None
    sequence_pieces = []

    with fasta_path.open("r", encoding="utf-8", errors="replace") as fasta_file:
        for line in fasta_file:
            line = line.rstrip()
            if line.startswith(">"):
                if current_accession is not None:
                    yield current_accession, "".join(sequence_pieces)
                current_accession = extract_accession(line)
                sequence_pieces = []
            elif line:
                sequence_pieces.append(line)

    # A última proteína do arquivo não é seguida por outro ">", então é entregue aqui.
    if current_accession is not None:
        yield current_accession, "".join(sequence_pieces)


def read_family_sample(
    fasta_path: Path,
    family_index: int,
    maximum_samples: int | None,
    maximum_sequence_length: int | None,
    random_generator: random.Random,
) -> list[ProteinRecord]:
    """Lê uma família, opcionalmente mantendo só uma amostra aleatória uniforme.

    Quando maximum_samples é None, todas as proteínas elegíveis são mantidas.
    Caso contrário, usa-se a amostragem por reservatório (algoritmo R), que
    sorteia uma amostra uniforme em uma única passada pelo arquivo, sem saber de
    antemão quantas proteínas ele tem. A ideia: as primeiras maximum_samples
    proteínas enchem o reservatório; a partir daí, a proteína de número n
    sorteia uma posição entre 0 e n-1, e se a posição cair dentro do
    reservatório, substitui quem estava lá. Com isso, cada proteína do arquivo
    termina com a mesma chance de ser escolhida. Fazemos assim porque ler tudo
    para a memória só para sortear 200 seria um desperdício enorme em famílias
    de milhões de entradas.

    Exemplo: com maximum_samples igual a 3 e 10 proteínas no arquivo, a quarta
    proteína sorteia um número de 0 a 3 e entra no reservatório só se sair 0, 1
    ou 2, ou seja, com probabilidade 3 em 4.

    Se maximum_sequence_length for informado, proteínas mais longas são
    ignoradas antes de entrarem na contagem.
    """
    kept_records = []
    eligible_count = 0

    for accession, sequence in read_fasta_records(fasta_path):
        if maximum_sequence_length is not None and len(sequence) > maximum_sequence_length:
            continue

        eligible_count += 1
        record = ProteinRecord(accession, family_index, sequence)

        if maximum_samples is None or len(kept_records) < maximum_samples:
            kept_records.append(record)
        else:
            random_position = random_generator.randrange(eligible_count)
            if random_position < maximum_samples:
                kept_records[random_position] = record

    print(f"{fasta_path.stem}: {eligible_count} elegíveis, {len(kept_records)} mantidas")
    return kept_records


def remove_proteins_in_multiple_families(records: list[ProteinRecord]) -> list[ProteinRecord]:
    """Remove as proteínas que apareceram em mais de uma família.

    Uma proteína pode ter vários domínios e, portanto, aparecer nos arquivos de
    duas famílias. Como cada proteína do nosso conjunto precisa de exatamente um
    rótulo para a avaliação ser justa, as ocorrências repetidas são descartadas
    por completo, em vez de escolhermos uma família arbitrariamente.

    Primeiro contamos quantas vezes cada código de acesso aparece, e depois
    copiamos apenas os registros cujo código apareceu uma única vez.
    """
    occurrences_by_accession = {}
    for record in records:
        if record.accession in occurrences_by_accession:
            occurrences_by_accession[record.accession] += 1
        else:
            occurrences_by_accession[record.accession] = 1

    unique_records = []
    removed_count = 0
    for record in records:
        if occurrences_by_accession[record.accession] == 1:
            unique_records.append(record)
        else:
            removed_count += 1

    if removed_count > 0:
        print(f"removidos {removed_count} registros de proteínas presentes em mais de uma família")
    return unique_records


def load_protein_dataset(
    directory: Path,
    maximum_per_family: int | None = None,
    maximum_sequence_length: int | None = None,
    random_seed: int = 42,
) -> ProteinDataset:
    """Lê todos os arquivos .fasta do diretório e monta o ProteinDataset.

    Cada arquivo é uma família, e a ordem alfabética dos nomes define o índice
    de cada uma. A semente do sorteio é fixa por padrão para que duas execuções
    produzam exatamente o mesmo conjunto, o que é indispensável para que os
    experimentos do relatório sejam reproduzíveis.

    Depois da leitura e da deduplicação, os registros são copiados para o
    formato compacto: os textos são colados em um único bloco de bytes, e os
    offsets são calculados com uma soma acumulada. A colagem usa um único join
    no final, porque colar em um laço (texto += novo) copiaria o bloco inteiro a
    cada passo e ficaria extremamente lento.
    """
    fasta_paths = sorted(directory.glob("*.fasta"))
    if len(fasta_paths) == 0:
        raise FileNotFoundError(f"nenhum arquivo .fasta encontrado em {directory}")

    random_generator = random.Random(random_seed)
    family_names = []
    all_records = []

    for family_index in range(len(fasta_paths)):
        fasta_path = fasta_paths[family_index]
        family_names.append(fasta_path.stem)
        family_records = read_family_sample(
            fasta_path,
            family_index,
            maximum_per_family,
            maximum_sequence_length,
            random_generator,
        )
        all_records.extend(family_records)

    records = remove_proteins_in_multiple_families(all_records)

    record_count = len(records)
    accessions = []
    family_indices = np.zeros(record_count, dtype=np.uint8)
    sequence_offsets = np.zeros(record_count + 1, dtype=np.int64)
    sequence_pieces = []
    running_total = 0

    for record_index in range(record_count):
        record = records[record_index]
        accessions.append(record.accession)
        family_indices[record_index] = record.family_index
        sequence_pieces.append(record.sequence)
        running_total += len(record.sequence)
        sequence_offsets[record_index + 1] = running_total

    return ProteinDataset(
        accessions=accessions,
        family_names=family_names,
        family_indices=family_indices,
        sequence_offsets=sequence_offsets,
        residues="".join(sequence_pieces).encode("ascii"),
    )


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--directory", type=Path, default=Path("../../data/sequences/initial-test"))
    argument_parser.add_argument("--maximum-per-family", type=int, default=None)
    argument_parser.add_argument("--maximum-sequence-length", type=int, default=None)
    argument_parser.add_argument("--random-seed", type=int, default=42)
    arguments = argument_parser.parse_args()

    dataset = load_protein_dataset(
        arguments.directory,
        maximum_per_family=arguments.maximum_per_family,
        maximum_sequence_length=arguments.maximum_sequence_length,
        random_seed=arguments.random_seed,
    )

    lengths = dataset.sequence_lengths()
    median_length = np.percentile(lengths, 50)
    percentile_95_length = np.percentile(lengths, 95)
    longest_length = lengths.max()

    print(f"\ntotal: {len(dataset)} sequências, {len(dataset.residues) / 1e6:.1f} MB de resíduos")
    print(f"comprimento: mediana {median_length:.0f}, p95 {percentile_95_length:.0f}, máximo {longest_length}")
    for family_index in range(len(dataset.family_names)):
        # A comparação gera um vetor de verdadeiro/falso e count_nonzero conta os verdadeiros.
        family_count = np.count_nonzero(dataset.family_indices == family_index)
        print(f"  {dataset.family_names[family_index]}: {family_count}")