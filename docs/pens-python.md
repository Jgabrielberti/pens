pens: estado do projeto e decisões
Documento de acompanhamento do trabalho de Programação Concorrente e Paralela. Data: 07/12/2026. Serve como ponto de partida para quem entra no projeto e como registro das decisões já tomadas, com o motivo de cada uma.
1. Contexto da disciplina
O grupo (2 a 3 pessoas) escolhe uma aplicação ou algoritmo e aplica controle de concorrência e paralelismo para melhorar seu desempenho. Algoritmos simples (multiplicação de matrizes, soma de vetores) ou ganhos que venham só de paralelizar laços simples não são aceitos. A avaliação olha requisitos cumpridos, apresentação, relatório e a coerência da metodologia e dos resultados em relação à aplicação.
Entregas: relatório de 5 a 15 páginas no padrão ABNT (capa, sumário, introdução, objetivo, contexto/histórico, metodologia com escolhas justificadas, experimentos e resultados, discussão, conclusão, referências), o código e slides para no máximo 15 minutos, com todos os integrantes apresentando. Os arquivos vão em um .zip ou .rar chamado "GrupoX_NomeSobrenome_NomeSobrenome", enviado por uma só pessoa do grupo no Classroom até 18/01/2027 às 07h59.
A partir de hoje restam cerca de 6 semanas, incluindo o fim de ano. O plano original supunha 8 semanas, então o escopo mínimo precisa ser protegido (seção 8).
2. O que é o pens
pens significa Protein Embedding Neighbor Search. É um índice de busca de vizinhos mais próximos (HNSW) escrito em Rust, com foco em concorrência, para embeddings de proteínas. Dada uma proteína de consulta, ele devolve as K proteínas mais parecidas no espaço de embeddings, que são candidatas a homólogas.
A contribuição que a disciplina avalia é o índice concorrente: inserções paralelas no grafo com sincronização por nó, consultas simultâneas à construção, distâncias com SIMD e análise de escalabilidade. Ferramentas existentes (hnswlib, Faiss) entram como baseline e régua, não como solução.
Escopo em camadas
1.  Mínimo: HNSW em Rust, uma thread, validado contra busca exata; depois versão concorrente; benchmark de recall, consultas por segundo e número de threads contra hnswlib e Faiss.
2.  Extensão A: pipeline buscar e alinhar, com os top-K vizinhos alinhados por programação dinâmica sobre embeddings por resíduo (inspirado no ARIES).
3.  Extensão B: quantização dos vetores e índice em memória mapeada.
4.  Extensão C: partição do espaço com k-means (e-means) e um HNSW por partição, estilo IVF.
5.  Extensão D: clusterização de famílias sobre o grafo de vizinhos.
O ARIES é um alinhador que usa embeddings por resíduo, e não uma busca top-K; o pens é a etapa de recuperação que viria antes de um alinhamento desse tipo.
3. Decisões tomadas
Tema
Decisão
Motivo
Linguagem do índice
Rust
segurança contra data races no código seguro, ferramental padronizado (Cargo, rustfmt, clippy), mesmo domínio de bancos vetoriais como o Qdrant
Linguagem dos embeddings
Python com PyTorch
o ecossistema dos modelos de linguagem de proteínas está lá
Organização
monorepo com workspace Cargo e pasta pens-python
uma única base de código, fronteiras claras entre crates
Modelo de embeddings (desenvolvimento)
ESM-2 de 35M parâmetros (480 dimensões)
rápido o bastante para iterar; modelos maiores só para experimentos finais
Vetor por proteína
média dos vetores dos resíduos (mean pooling)
padrão simples e forte para tarefas no nível de proteína; perde posição e ordem
Dados de desenvolvimento
cinco famílias Pfam do Swiss-Prot (apenas entradas revisadas)
rótulos confiáveis, curados por humanos
Proteínas longas
excluídas (mais de 1022 resíduos) na versão 1
limite de entrada do ESM-2; janelamento fica para depois
Normalização
vetores salvos sem normalizar
permite testar as duas variantes no Rust; o cabeçalho registra o flag
Métrica de similaridade
a decidir por experimento (cosseno ou produto interno após normalizar)
com vetores de norma 1, cosseno, produto interno e distância euclidiana dão o mesmo ranking
Verdade de referência
busca exata por força bruta no Rust
única forma de medir o recall do HNSW
Famílias usadas
PF00001 (receptor de 7 hélices transmembrana, rodopsina), PF00069 (domínio de proteína quinase), PF00076 (motivo de reconhecimento de RNA), PF00089 (tripsina) e PF00106 (desidrogenase de cadeia curta). Foram baixadas com a consulta xref:pfam-PFxxxxx AND reviewed:true e salvas em data/sequences/ com o nome da família, por exemplo PF00001.fasta. Proteínas que apareciam em mais de uma família (8 registros) foram removidas, para que cada proteína tenha um único rótulo.
4. Estado atual
Concluído
• Leitura dos FASTA (sequences.py): lê as famílias, remove proteínas em mais de uma família e guarda tudo em um buffer contíguo com vetor de offsets. Total lido: 7942 proteínas (PF00001: 1756, PF00069: 3149, PF00076: 1438, PF00089: 843, PF00106: 756), com mediana de 405 resíduos, percentil 95 de 1075 e máximo de 35213.
• Geração de embeddings com o ESM-2 35M (esm2_35m_embeddings.py, mais embedding_files.py e embedding_utils.py): 7486 proteínas com até 1022 resíduos, 480 dimensões, em CPU, 43 minutos (2,9 proteínas por segundo).
• Teste de sanidade: cosseno médio de 0,905 entre pares da mesma família e 0,798 entre famílias diferentes.
Em aberto
• Leitor do .bin, distâncias e busca exata em Rust.
• O índice HNSW (versão com uma thread e depois a concorrente).
• Benchmarks e baselines.
• Conjunto grande para os experimentos de escala.
Como interpretar o teste de sanidade
A diferença entre 0,905 e 0,798 mostra que os embeddings carregam informação de família, mas os dois valores são altos. Isso é característico de embeddings com média: os vetores ficam concentrados em uma região do espaço, o que torna a discriminação entre vizinhos mais difícil. Possíveis remédios, a testar: centralizar os vetores (subtrair a média do conjunto), normalizar, ou usar uma camada intermediária do modelo. O teste definitivo é outro: para cada proteína, buscar os K vizinhos exatos e medir a fração que pertence à mesma família.
5. Formato dos arquivos de embeddings
Cada conjunto fica em uma pasta, por exemplo data/embeddings/esm2_35m/initial_test/, com três arquivos.
embeddings.bin: cabeçalho fixo de 64 bytes seguido da matriz de números de 32 bits (float) em little-endian, linha a linha. Layout do cabeçalho (todos os inteiros em little-endian, sem padding entre campos):
Posição (bytes)
Tamanho
Campo
0
8
bytes mágicos "PENSEMB" seguidos de um byte zero
8
4
versão do formato (1)
12
8
quantidade de vetores
20
4
dimensão
24
4
tipo numérico (0 = float de 32 bits)
28
4
normalizado (0 ou 1)
32
32
zeros, até completar 64 bytes
O arquivo deve ter exatamente 64 + quantidade × dimensão × 4 bytes. O campo de 8 bytes na posição 12 não está alinhado em 8, então o leitor em Rust deve lê-lo com u64::from_le_bytes sobre uma fatia de bytes, e não por conversão de ponteiro.
labels.tsv: uma linha por proteína, com a primeira linha de cabeçalho (accession e family, separados por tab). A linha i da tabela corresponde à linha i da matriz, e essa correspondência é o que permite avaliar se os vizinhos são da mesma família.
metadata.json: modelo usado, dimensão, quantidade de vetores, limite de comprimento, flag de normalização, semente e nomes das famílias, para que cada experimento seja reproduzível. Observação: o campo normalized: false indica apenas que o script foi rodado sem a opção --normalize, que é o comportamento desejado nesta fase.
6. Arquitetura do código em Rust
Dependências: pens-core não depende de nada do projeto; pens-hnsw depende de pens-core; pens-bench e pens-cli dependem dos dois.
Crate
Responsabilidade
pens-core
leitor do .bin e do labels.tsv (estrutura com um buffer contíguo de números e um método que devolve a linha i como fatia), funções de distância com SIMD, busca exata por força bruta
pens-hnsw
o grafo (nós são apenas índices numéricos, com listas de vizinhos por camada), sorteio de níveis, inserção, busca, e toda a sincronização para concorrência
pens-bench
cálculo de recall contra a busca exata, medição de consultas por segundo e escalabilidade por número de threads, harness de comparação com hnswlib e Faiss
pens-cli
binário pens que só interpreta argumentos e chama as bibliotecas (por exemplo pens build, pens query, pens bench)
Princípio: os vetores ficam no buffer contíguo do dataset e o grafo guarda só índices, em vez de copiar um vetor para cada nó. Isso mantém os dados compactos e favorece o cache.
7. Divisão de tarefas (proposta)
• Pessoa A, base e distâncias: leitor do .bin e do TSV, distâncias com SIMD, busca exata. É a primeira dependência dos outros e deve ficar pronta primeiro.
• Pessoa B, o índice: HNSW com uma thread, validado contra a busca exata, e depois a versão concorrente com sincronização por nó.
• Pessoa C, dados e avaliação: geração dos embeddings em escala (GridUnesp ou máquina com GPU), harness de benchmark, baselines, gráficos e estrutura do relatório.
Acordo de interface logo no início: uma estrutura de dataset com o método que devolve a linha i, e uma função de distância com assinatura fixa. Com isso, A, B e C trabalham em paralelo sem esperar uns pelos outros.
8. Cronograma (proposta, 6 semanas)
Semana
Foco
1 (07 a 13/12)
leitor, distâncias e busca exata; esqueleto do HNSW de uma thread
2 (14 a 20/12)
HNSW correto com recall validado; geração dos embeddings grandes em paralelo
3 (21 a 27/12)
versão concorrente (feriados: manter a meta pequena)
4 (28/12 a 03/01)
benchmarks contra hnswlib e Faiss, conjunto grande
5 (04 a 10/01)
extensões somente se o mínimo estiver sólido; gráficos finais
6 (11 a 18/01)
relatório ABNT e slides; ensaio da apresentação
O escopo mínimo (camada 1 da seção 2) é o que precisa estar pronto ao fim da semana 4. As extensões só entram depois disso.
9. Riscos e questões em aberto
• Prazo apertado: são 6 semanas, incluindo as festas de fim de ano.
• Proteínas longas: 456 proteínas (cerca de 6%) foram excluídas por passarem de 1022 resíduos. Uma etapa de janelamento (janelas sobrepostas e média dos resíduos) pode incluí-las depois. Proteínas com vários domínios têm um embedding médio que mistura sinais, o que é uma limitação a registrar no relatório.
• Concentração dos vetores: cosseno alto entre famílias diferentes pode reduzir a discriminação; testar centralização e normalização.
• Conjunto grande: com 7486 vetores a força bruta já é rápida, então os experimentos de escalabilidade precisam de um conjunto maior. Opções: gerar embeddings em escala no GridUnesp (GPUs L40S), ou usar os embeddings por proteína do Swiss-Prot que o UniProt distribui (gerados com o ProtT5, 1024 dimensões), juntando os rótulos do Pfam pelo código de acesso.
• Ambiente Python: o projeto está em Python 3.14; se o PyTorch der problemas, fixar a versão 3.12.
10. Como reproduzir o estado atual
A partir da pasta do projeto Python: uv run python -m sequences --directory ../data/sequences lê e resume o dataset, e uv run python esm2_35m_embeddings.py gera os embeddings (aceita --maximum-per-family para testes rápidos, e --normalize). Os dados ficam em data/ e não são versionados; o .gitignore deve conter target/, data/ e .venv/.
11. Glossário
FASTA: formato de texto para sequências, em que uma linha começando com ">" abre uma proteína e as linhas seguintes são sua sequência de aminoácidos.
Pfam: banco de famílias de domínios de proteínas. Um domínio é um trecho com função e estrutura próprias; uma família agrupa domínios evolutivamente relacionados.
Swiss-Prot (revisado) e TrEMBL (não revisado): as duas seções do UniProtKB. A primeira é curada por humanos e pequena, a segunda é automática e enorme, com muita redundância.
Homólogas: proteínas com ancestral comum, que costumam ter sequência, estrutura e função parecidas.
Embedding: vetor de números que um modelo de linguagem de proteínas associa a uma proteína (ou a cada resíduo), de modo que proteínas parecidas fiquem próximas no espaço.
Mean pooling: média dos vetores de todos os resíduos de uma proteína, para obter um único vetor de tamanho fixo.
HNSW: estrutura de grafo em camadas para busca aproximada de vizinhos mais próximos; poucos nós nas camadas altas permitem saltos longos, e a camada de baixo contém todos os nós.
Recall: fração dos vizinhos verdadeiros (obtidos pela busca exata) que a busca aproximada conseguiu encontrar.
QPS: consultas por segundo.
Força bruta (busca exata): comparar a consulta com todos os vetores; é lenta, mas exata, e serve de verdade de referência.
Baseline: implementação de referência (hnswlib, Faiss) contra a qual os resultados são comparados.