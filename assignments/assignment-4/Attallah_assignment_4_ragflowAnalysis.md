
George Attallah, 
CS370-102 NJIT, 
gma35@njit.edu
--

## 1. Deep document understanding vs naive chunking (10 pts)
RAGFlow emphasizes layout-aware document parsing (tables, structure, metadata) through its DeepDoc engine and configurable PDF parsers.

Why does deep document understanding outperform fixed-size chunking in enterprise RAG? Discuss implications for:

- Retrieval fidelity
- Index design
- Preprocessing cost

## Answer 1) 

### _Retrieval Fidelity Analysis_

Deepdoc has multiple modes or pdf parsing including 
* OCR (optical character recoginition)
* TSR (Table structure recognition)
* DLR (Document layout recognition)
* Naive mode (pure text parsing for efficiency) 

**note**: you are still constrained by the model context window, making the quality of chunk boundaries critical


lay-out aware document parsing allows chunking in prepocessing to be document structure aware (which can mean context aware). As opposed to fixed size (naive) chunking which results in a large amount of semantic loss meaning retrieval may require multiple queries to capture the full answer or lead to hallucinations due to context free 

The benefit for retrieval fidelity of deepdoc is that human made pdfs are often designed to be visually parsed and use certain strucutres like tables / images that interlay or seperate text. The seperations imposed by these structures can be semantically significant in the context of the text (which is actually a form of though seperation in human written text) is essential for correctly citing documents and pulling accurate context aware content from them.  

According to their docs
```
""
If no rerank model is selected, weighted keyword similarity will be combined with weighted vector cosine similarity.

If a rerank model is selected, weighted keyword similarity will be combined with weighted vector reranking score.
"" (https://ragflow.io/docs/run_retrieval_test) 
```

this is of course contrasted with a naive RAG pipeline which may rely primarily on vector similarity without leveraging document structure, which can degrade retrieval quality when semantic boundaries are not preserved.

This reduces the burden on the LLM during context assembly, as fewer cross-chunk dependencies are required to reconstruct a complete answer.

Summary : 
* Preserves semantic boundaries (tables, sections, captions)
* Reduces context fragmentation
* Improves precision and recall
* Avoids hallucinations caused by incomplete chunks



### _Index Design Analysis:_

- in the **naive approach** , fixed size chunking will process the entire document in text format (which may not be the ebst strucutre to retrieve all semantic information )
  - chunk boundaries are arbitrary and not aligned with semantic structure
- with **deepdoc** are indexed in accordance to seperation by document structure 


According to the deepdoc README: 
```
""
Documents from different domain may have various layouts, like, newspaper, magazine, book and résumé are distinct in terms of layout. Only when machine have an accurate layout analysis, it can decide if these text parts are successive or not,or this part needs Table Structure Recognition(TSR) to process, or this part is a figure and described with this caption. We have 10 basic layout components which covers most cases:

        * Text
        * Title
        * Figure
        * Figure caption
        * Table
        * Table caption
        * Header
        * Footer
        * Reference
        * Equation
""
(https://github.com/infiniflow/ragflow/blob/main/deepdoc/README.md)
```

**DeepDoc changes the unit of retrieval from arbitrary text windows to meaningful document primitives.**

Summary: 
  * Enables structure-aware chunking (section-level, table-level)
  * Supports metadata-rich indexing (titles, layout roles)
  * Produces cleaner embeddings (less semantic mixing)
  * Allows specialized handling of tables/figures

### _Preprocessing cost:_

Of course deepdoc strategy is more computationally expensive than the naive approach as you must first run inference with a model to split the docuemtn into structure aware chunks while the naive approach just divide document by character count. 

deepdoc has an expensive upfront cost, but improves all downstream retrieval. 

However, this approach introduces trade-offs. DeepDoc pipelines are sensitive to errors in OCR or layout recognition, which can propagate into incorrect chunking and degrade retrieval quality. Additionally, over-segmentation may produce too many small chunks, increasing index size and retrieval overhead.

In contrast, naive chunking may be preferable in low-latency or real-time ingestion settings, or when documents are already clean, unstructured text (e.g., logs or plain text corpora), where layout information provides minimal additional value.

## 2. Chunking strategy: template vs semantic (10 pts)
RAGFlow supports configurable chunking strategies rather than a single method.

Compare:

* Template-based chunking vs Embedding-driven semantic segmentation
  * Which one fails under:
    * Highly structured documents (e.g., financial reports)
    * Loosely structured corpora (e.g., chat logs)


## Answer 2)

**note**: the documentation indicates the following : 

```
""From v0.21.0 onward, RAGFlow supports ingestion pipeline for customized data ingestion and cleansing workflows."" (https://ragflow.io/docs/configure_knowledge_base)
```

Thus we assume here that template-based chunking allows for configurable data ingestion pipeline. 

### _Template-based chunking_ --> Highly structured documents
Of course the **template-based chunking** is optimal for **highly structured documents**

for example, in evaluation of a financial report, medical document, legal documents, etc... especially those in which a standard has been set the template based chunking will be the optimal strategy particularly because they predifined and allow for user defined keyword searching and have structures that can be consistently parsed using predefined schemas or field boundaries

An example from their documenation that indicates that resumes are an example of unstructured text:

```
""
The résumé is a very complicated kind of document. A résumé which is composed of unstructured text with various layouts could be resolved into structured data composed of nearly a hundred of fields...
"" (https://github.com/infiniflow/ragflow/blob/main/deepdoc/README.md)
```

 (a person can realistically insert any number of unexpected categorical seperators in their resume i.e. personal hobbies / interests / overview / etc... ) or documents may be unorganized.

#### Drawbacks
1. Fails when document structure is inconsistent or undefined 
2. Rigid rules cannot generalize to unseen formats
3. Sensitive to schema drift or variation in formatting

### _Embedding-driven semantic segmentation_ --> Loosely structured corpora

**Embedding driven semantic segmantation** is of course the strategy of projecting high dimensional vector spaces (vocabularies) into lower dimensional vector spaces where semantically similar concepts map closer together (by some metric - i.e. cosine similarity) in the lower dimensional space. This of course allows us to generalize without accounting for the various cases explicitly on **loosely structures / unstructured** this can be particularly useful when there is no categorical / strucutral seperation that can be assumed in the data , however this of course has several drawbacks. 

However, this approach can fail in highly structured documents where meaning is tied to explicit layout. For example, in financial tables, relationships between rows and columns are critical, and purely semantic chunking may break these relationships, leading to loss of contextual integrity.

### _Failure Modes Comparison_

- **Template-based chunking fails on loosely structured corpora :**
  - Assumes consistent structure or predefined fields
  - Cannot adapt to irregular, noisy, or evolving formats
  - Leads to incorrect segmentation or missed semantic groupings

- **Embedding-driven semantic segmentation fails on highly structured documents:**
  - Ignores explicit document structure (tables, sections, headers)
  - May split logically cohesive units (e.g. rows of a table or financial statements)
  - Produces chunks that are semantically similar but structurally incorrect, reducing retrieval precision

This trade-off generalizes beyond RAGFlow to any RAG system, where the choice between rule-based and semantic chunking depends on the degree of structure and consistency in the underlying data.

## 3. Hybrid retrieval architecture (10 pts)
RAGFlow combines lexical (BM25), vector similarity, and re-ranking.

Formally analyze why hybrid retrieval improves recall and precision. 

Provide concrete failure cases for:
- Lexical-only
- Vector-only
- Hybrid (edge case)

## Answer 3)


- Lexical-only (BM25) 
  * BM25 retrieves exact matches and rare terms well
### $$Score(D,Q) = \sum_{i=1}^{n}IDF(q_{i}) \frac{f(q_{i}, D)(k_{1}+1)}{f(q_{i}, D)+k_{1}(1-b+b\frac{|D|}{avgdl})} $$

- Vector-only
  *  embeddings retrieve paraphrases and semantically equivalent passages
### $$Score(D,Q) = \cos(\mathbf{e}_Q,\mathbf{e}_D) = \frac{\mathbf{e}_Q \cdot \mathbf{e}_D}{\|\mathbf{e}_Q\|\|\mathbf{e}_D\|}$$
- Hybrid 
  * combining them reduces the chance that one retrieval bias dominates candidate generation 
  * reranking then filters the enlarged candidate set for final precision
### $$Score(D,Q)=\alpha\left[\sum_{i=1}^{n} IDF(q_i)\frac{f(q_i,D)(k_1+1)}{f(q_i,D)+k_1\left(1-b+b\frac{|D|}{avgdl}\right)}\right]+(1-\alpha)\frac{\mathbf{e}_Q \cdot \mathbf{e}_D}{\|\mathbf{e}_Q\|\|\mathbf{e}_D\|}$$



s.t. $\alpha$ is a tunable parameter based on the use case , $D$ is the document and $q_{i}$ $\epsilon$ $Q$ is a term in the query

**note** $IDF$ is a function that measures the rarity of a term across a document to determine its importance 

Of course these all have limitations which can be deduced from their definitions 

### Failure-Cases

- Lexical-only: 
  * Vocabulary mismatch: relevant documents may use different terminology than the query (e.g., synonyms, paraphrases, or acronyms)
  * Vocubalar mismatches can lead to words appearing in the query that literally do not exist in the the searchable corpus.
  * Lexical search relies entirely on keyword overlap, causing it to fail when synonyms, paraphrasing, or different terminology are used to describe the same concept.
- Vector-only: 
  * Highly specific searches like identification hashes for example that carry almost no discernable semantic value by themselves. 
  * short queries can result in lack of context which leads to poor reasoning about semanitcs that can only be inferred by context. i.e. if I am looking at a resume the word experience may appear in many contexts if the query is just "experience" the user likly wants the experience section but may not reciebve it as there are several singular "experience" instances on a resume that may havea higher cos similarity than the keyword "experiences" for that section of the resume. 
- Hybrid (edge case) : 
  *  Score Disparity in Fusion (Score Calibration): A critical failure point occurs when combining results because BM25 scores (often relatively high numbers) and cosine similarity scores (often relatively low numbers) are on completely different scales. Naively merging them (e.g., using Reciprocal Rank Fusion) can improperly weight results, particularly in the "long tail" of search results.


### Formal Analysis of why hybrid retrieval improves recall and precision

Let $R_L$ be the set of documents retrieved by lexical search and $R_V$ the set retrieved by vector similarity. In practice:

- BM25 (lexical) minimizes false positives when exact terms are present, but suffers from false negatives when relevant documents use different vocabulary.
- Vector retrieval reduces false negatives by capturing semantic similarity, but introduces false positives by retrieving loosely related documents in embedding space.

Hybrid retrieval constructs a candidate set $R_H = R_L \cup R_V$, increasing recall by reducing missed relevant documents during initial retrieval. However, this expanded set may contain additional noise.

A downstream reranking stage then applies a more expressive scoring function (e.g., cross-encoder or contextual scoring) over $R_H$, filtering out false positives and restoring precision.

Thus, hybrid retrieval improves:
- **Recall** via union of complementary retrieval sets
- **Precision** via reranking over a higher-quality candidate pool

## 4. Multi-stage retrieval pipeline (10 pts)
RAGFlow decomposes retrieval into candidate generation, re-ranking, and query refinement.

Why is a multi-stage pipeline superior to a single-pass ANN search? Discuss:
- Recall vs latency trade-off
- Cascading error propagation

## Answer 4)

## 5. Indexing strategy and storage backends (10 pts)
RAGFlow builds retrieval-optimized indexes rather than relying on generic storage, with support for switching between doc engines including Elasticsearch and Infinity.
Define design criteria for selecting a backend:
Elasticsearch-like hybrid store
Vector-native DB
Graph-augmented store
What workloads favor each?

## 6. Query understanding and reformulation (10 pts)
RAGFlow incorporates query rewriting and semantic gap handling in its pipeline via its multi-turn optimization feature.
Why is query transformation (e.g., expansion, decomposition) critical in RAG? Compare:
Static query to retrieval
Iterative query refinement (agent-driven)

## 7. Knowledge representation layer (10 pts)
RAGFlow can construct embeddings, metadata layers, and knowledge graphs.
Compare three representations:
Dense vector space
Relational schema
Knowledge graph
How does each affect:
Compositional reasoning
Retrieval explainability


## 8. Data ingestion pipeline architecture (10 pts)
RAGFlow provides an ingestion pipeline that converts heterogeneous data into indexed knowledge.
Design a robust ingestion system. Address:
Schema normalization across sources
Incremental indexing
Consistency vs throughput trade-offs

## 9. Memory design in RAG systems (10 pts)
RAGFlow introduces memory components for long-running interactions, with evolving support across v0.23 and v0.24.
Compare memory architectures:
Vector memory (semantic recall)
Structured memory (SQL/graph)
Episodic logs (temporal traces)


## 10. End-to-end system decomposition (10 pts)
RAGFlow spans ingestion, indexing, retrieval, reasoning, and serving (see system architecture).
Design a microservices architecture for RAGFlow. Specify:
Stateless vs stateful services
Scaling strategy per component
Failure isolation boundaries

```mermaid
flowchart TB

    %% =========================
    %% EXTERNAL ACCESS
    %% =========================
    subgraph EXT[External Access]
        Clients["Clients / SDKs / UI<br/>Role: External clients<br/>State Class: Stateless"]
        LB{"Nginx Load Balancer<br/>Role: Edge entrypoint<br/>State Class: Stateless<br/>Scaling: Horizontal autoscaling"}
    end

    %% =========================
    %% STATELESS SERVICES
    %% =========================
    subgraph STATELESS[Stateless Services]
        API["API Gateway<br/>Role: Request routing, auth, serving entry<br/>State Class: Stateless<br/>Scaling: Horizontal Pod Autoscaling<br/>Failure Isolation: Edge circuit breakers and timeout boundary"]

        Admin["Admin Service<br/>Role: Control plane and system administration<br/>State Class: Stateless<br/>Scaling: Horizontal replicas<br/>Failure Isolation: Control-plane boundary"]

        QueryOrch["Query Orchestrator<br/>Role: Retrieval and reasoning coordination<br/>State Class: Stateless<br/>Scaling: Horizontal on CPU, optional GPU workers for bursty workloads<br/>Failure Isolation: Query-path boundary"]

        Ingest["Ingestion Workers<br/>Role: Background ingestion jobs<br/>State Class: Stateless<br/>Scaling: Independent worker pool<br/>Failure Isolation: Async ingestion boundary"]

        DeepDoc["DeepDoc Pipeline<br/>Role: Layout, OCR, table extraction<br/>State Class: Stateless<br/>Scaling: CPU/GPU worker pool<br/>Failure Isolation: Parsing boundary"]

        Indexer["Index Builder<br/>Role: Embedding, chunk upsert, index writes<br/>State Class: Stateless<br/>Scaling: Independent worker pool<br/>Failure Isolation: Indexing boundary"]
    end

    %% =========================
    %% STATEFUL SERVICES
    %% =========================
    subgraph STATEFUL[Stateful Services / Data Layer]
        MQ[("Message Queue<br/>Role: Async handoff and backpressure control<br/>State Class: Stateful<br/>Scaling: Replicated brokers / partitions<br/>Failure Isolation: Queue decouples ingestion from serving<br/>Examples: Redis, RabbitMQ")]

        MetaDB[("Metadata DB<br/>Role: Metadata, configs, lineage<br/>State Class: Stateful<br/>Scaling: Primary-replica, read replicas<br/>Failure Isolation: Metadata boundary<br/>Examples: PostgreSQL, MySQL")]

        ObjStore[("Object Storage<br/>Role: Raw files and parsed artifacts<br/>State Class: Stateful<br/>Scaling: Replication / erasure-coded storage<br/>Failure Isolation: Storage boundary<br/>Examples: MinIO, Ceph")]

        Indices[("Retrieval Indices<br/>Role: Vector + lexical retrieval layer<br/>State Class: Stateful<br/>Scaling: Sharding and replication<br/>Failure Isolation: Retrieval boundary, degraded search possible<br/>Examples: Elasticsearch, Infinity, OpenSearch")]

        Model["LLM Providers<br/>Role: Reranking and generation backend<br/>State Class: External / Stateful<br/>Scaling: GPU pool or managed API autoscaling<br/>Failure Isolation: Provider boundary<br/>Examples: OpenAI, vLLM, Llama"]
    end

    %% =========================
    %% FAILURE ISOLATION BOUNDARIES
    %% =========================
    F_Ingest["Failure Isolation Boundary<br/>Ingestion failures do not block online query serving"]
    F_Retrieve["Failure Isolation Boundary<br/>Retrieval can degrade gracefully if one index path is unavailable"]
    F_Model["Failure Isolation Boundary<br/>Model / reasoning failures must not corrupt metadata or indexes"]

    %% =========================
    %% PRIMARY FLOWS
    %% =========================
    Clients --> LB
    LB --> API
    LB --> Admin

    %% Query path
    API --> QueryOrch
    QueryOrch --> Indices
    QueryOrch --> Model

    %% Ingestion path
    API -. "async handoff" .-> MQ
    MQ -. "triggers" .-> Ingest
    Ingest ==> DeepDoc
    DeepDoc ==> Indexer

    %% Persistence path
    Admin --> MetaDB
    Indexer ==> MetaDB
    Indexer ==> ObjStore
    Indexer ==> Indices

    %% Boundary annotations
    MQ -.-> F_Ingest
    Indices -.-> F_Retrieve
    Model -.-> F_Model

    %% =========================
    %% STYLING
    %% =========================
    classDef stateless fill:#f9f9f9,stroke:#333333,stroke-width:1px,color:#000000;
    classDef stateful fill:#e1f5fe,stroke:#01579b,stroke-width:2px,color:#000000;
    classDef gateway fill:#f3e5f5,stroke:#4a148c,stroke-width:2px,color:#000000;
    classDef failure fill:#ffebee,stroke:#c62828,stroke-width:2px,color:#b71c1c;

    class Clients,API,Admin,QueryOrch,Ingest,DeepDoc,Indexer stateless;
    class MQ,MetaDB,ObjStore,Indices,Model stateful;
    class LB gateway;
    class F_Ingest,F_Retrieve,F_Model failure;
```

```mermaid
graph TD
    %% =========================
    %% EXTERNAL ACCESS
    %% =========================
    subgraph External_Access [External Access Layer]
        Clients("Clients / SDKs / UI<br/>External clients")
        LB{"Nginx Load Balancer<br/>Stateless, autoscales horizontally"}
    end

    %% =========================
    %% CORE SERVICES
    %% =========================
    subgraph Core_Services [Core Services & Orchestration]
        API("API Gateway<br/>Stateless edge router with circuit breakers")
        Admin("Admin Service<br/>Stateless control plane")
        QueryOrch("Query Orchestrator<br/>Stateless retrieval + reasoning coordinator<br/>Scales on CPUs / GPUs")
    end

    %% =========================
    %% SPECIALIZED PROCESSING
    %% =========================
    subgraph Processing [DeepDoc & Ingestion Engine]
        Ingest("Ingestion Workers<br/>Stateless background jobs")
        DeepDoc("DeepDoc Pipeline<br/>(Layout, OCR, Tables)<br/>CPU / GPU worker pool")
        Indexer("Index Builder<br/>Stateless worker pool")
    end

    %% =========================
    %% DATA AND MODEL LAYER
    %% =========================
    subgraph Data_Layer [Data & Model Layer]
        MQ[("Message Queue<br/>Stateful, replicated<br/>(Redis, RabbitMQ)")]
        MetaDB[("Metadata DB<br/>Stateful, replicated<br/>(PostgreSQL, MySQL)")]
        ObjStore[("Object Storage<br/>Stateful, replicated<br/>(MinIO, Ceph)")]
        Indices[("Retrieval Indices<br/>Sharded vector + lexical data<br/>(Elasticsearch, Infinity, OpenSearch)")]
        Model("LLM Providers<br/>External or local GPU pools<br/>(OpenAI, vLLM, Llama)")
        Failure("Failure Isolation Boundary<br/>Queue decouples ingestion from serving;<br/>query path can continue during indexing lag")
    end

    %% =========================
    %% CONNECTIONS
    %% =========================
    Clients --> LB
    LB --> API
    LB --> Admin

    API --> QueryOrch
    QueryOrch --> Indices
    QueryOrch --> Model

    API -. "Async handoff" .-> MQ
    MQ -. "Triggers" .-> Ingest
    Ingest ==> DeepDoc
    DeepDoc ==> Indexer

    Admin --> MetaDB
    Indexer ==> MetaDB
    Indexer ==> ObjStore
    Indexer ==> Indices

    MQ -.-> Failure

    %% =========================
    %% STYLING
    %% =========================
    classDef datastore fill:#e1f5fe,stroke:#01579b,stroke-width:2px,color:#000000;
    classDef compute fill:#f9f9f9,stroke:#333333,stroke-width:1px,color:#000000;
    classDef gateway fill:#f3e5f5,stroke:#4a148c,stroke-width:2px,color:#000000;

    class MQ,MetaDB,ObjStore,Indices datastore;
    class Clients,API,Admin,QueryOrch,Ingest,DeepDoc,Indexer,Model,Failure compute;
    class LB gateway;
```


```mermaid
graph TD
    %% =========================
    %% EXTERNAL ACCESS
    %% =========================
    subgraph External_Access [External Access Layer]
        Clients("Clients, SDKs & UI<br/>Stateless user interfaces")
        LB{"Nginx Load Balancer<br/>Autoscales horizontally"}
    end

    %% =========================
    %% CORE SERVICES
    %% =========================
    subgraph Core_Services [Core Services & Orchestration]
        API("API Gateway<br/>Stateless edge router with circuit breakers")
        Admin("Admin Service<br/>Stateless control plane")
        QueryOrch("Query & Reasoning<br/>Stateless, scales on CPUs/GPUs")
    end

    %% =========================
    %% SPECIALIZED PROCESSING
    %% =========================
    subgraph Processing [DeepDoc & Ingestion Engine]
        Ingest("Ingestion Workers<br/>Stateless background jobs")
        DeepDoc("DeepDoc Pipeline<br/>(Layout, OCR, Tables)<br/>GPU/CPU workers")
        Indexer("Index Builder<br/>Stateless worker pool")
    end

    %% =========================
    %% DATA AND MODEL LAYER
    %% =========================
    subgraph Data_Layer [Data & Model Layer]
        MQ[("Message Queues<br/>Stateful & replicated<br/>(Redis, RabbitMQ)")]
        MetaObj[("Databases & Object Storage<br/>Replicated metadata & files<br/>(PostgreSQL, MinIO)")]
        Indices[("Retrieval Indices<br/>Sharded vector & lexical data<br/>(Elasticsearch, Infinity)")]
        Model("LLM Providers<br/>External or local GPU pools<br/>(OpenAI, vLLM, Llama)")
    end

    %% =========================
    %% CONNECTIONS
    %% =========================
    
    %% Inbound
    Clients --> LB
    LB --> API
    LB --> Admin

    %% Synchronous Query Path
    API ==> QueryOrch
    QueryOrch --> Indices
    QueryOrch --> Model

    %% Asynchronous Ingestion Path
    API -. "Async handoff" .-> MQ
    MQ -. "Triggers" .-> Ingest
    Ingest ==> DeepDoc
    DeepDoc ==> Indexer

    %% State & Storage Persistence
    Admin --> MetaObj
    Indexer ==> MetaObj
    Indexer ==> Indices

    %% =========================
    %% STYLING (Forced black text for legibility)
    %% =========================
    classDef datastore fill:#e1f5fe,stroke:#01579b,stroke-width:2px,color:#000000;
    classDef compute fill:#f9f9f9,stroke:#333333,stroke-width:1px,color:#000000;
    classDef gateway fill:#f3e5f5,stroke:#4a148c,stroke-width:2px,color:#000000;
    
    class MQ,MetaObj,Indices datastore;
    class Clients,API,Admin,QueryOrch,Ingest,DeepDoc,Indexer,Model compute;
    class LB gateway;
```



```mermaid
flowchart TB

    %% =========================
    %% EXTERNAL ACCESS
    %% =========================
    subgraph EXT[External Access]
        U[Users / UI / SDK / API Clients]
        LB{Load Balancer}
    end

    U --> LB

    %% =========================
    %% CORE SERVICES
    %% =========================
    subgraph CORE[Core Services]
        API[API Service<br/>State: Stateless<br/>Scale: HPA<br/>Isolate: Edge / Circuit Breakers]
        ORCH[Orchestrator Service<br/>State: Stateless<br/>Scale: HPA<br/>Isolate: Workflow Boundary]
        QUERY[Query Service<br/>State: Stateless<br/>Scale: HPA<br/>Isolate: Query Boundary]
        RET[Retrieval Service<br/>State: Stateless<br/>Scale: HPA<br/>Isolate: Retrieval Boundary]
        REASON[Reasoning Service<br/>State: Stateless<br/>Scale: GPU + HPA<br/>Isolate: Model Boundary]
        ADMIN[Admin Service<br/>State: Stateless<br/>Scale: HPA<br/>Isolate: Control Plane]
        INGEST[Ingestion Service<br/>State: Stateless<br/>Scale: Worker Pool<br/>Isolate: Async Boundary]
        INDEXER[Index Builder Service<br/>State: Stateless<br/>Scale: Worker Pool<br/>Isolate: Index Boundary]
    end

    %% =========================
    %% DATA AND MODEL LAYER
    %% =========================
    subgraph DATA[Data and Model Layer]
        MQ[(Message Queue<br/>State: Stateful<br/>Scale: Replicas<br/>Isolate: Backpressure Boundary<br/>Includes: Redis / RabbitMQ)]
        META[(Meta DB<br/>State: Stateful<br/>Scale: Primary + Replica<br/>Isolate: Metadata Boundary<br/>Includes: MySQL / PostgreSQL / SQL Server)]
        OBJ[(Object Store<br/>State: Stateful<br/>Scale: Replica / Erasure Coding<br/>Isolate: Storage Boundary<br/>Includes: MinIO / Ceph)]
        VDB[(Vector Index<br/>State: Stateful<br/>Scale: Shard<br/>Isolate: Retrieval Boundary)]
        LEX[(Lexical Index<br/>State: Stateful<br/>Scale: Shard<br/>Isolate: Retrieval Boundary<br/>Includes: Elasticsearch / OpenSearch / Infinity)]
        MODEL[(Model Provider<br/>State: External / Stateful<br/>Scale: GPU Pool<br/>Isolate: Provider Boundary<br/>Includes: OpenAI / Llama / vLLM / Claude)]
    end

    %% =========================
    %% SPECIALIZED PROCESSING
    %% =========================
    subgraph DEEP[Specialized Processing: DeepDoc]
        DD[DeepDoc Service<br/>State: Stateless<br/>Scale: Worker Pool<br/>Isolate: Parsing Boundary]
        LAYOUT[Document Layout Analyze<br/>State: Stateless<br/>Scale: Worker Pool<br/>Isolate: Parsing Step]
        OCR[OCR<br/>State: Stateless<br/>Scale: Worker Pool<br/>Isolate: Parsing Step]
        TABLE[Table Recognition<br/>State: Stateless<br/>Scale: Worker Pool<br/>Isolate: Parsing Step]
    end

    %% =========================
    %% QUERY PATH
    %% =========================
    LB --> API
    API --> ORCH
    API --> ADMIN
    ORCH --> QUERY
    QUERY --> RET
    RET --> REASON
    REASON --> MODEL
    REASON --> API

    %% =========================
    %% INGESTION PATH
    %% =========================
    API -.-> MQ
    MQ -.-> INGEST
    INGEST --> DD
    DD --> LAYOUT
    DD --> OCR
    LAYOUT --> TABLE
    OCR --> TABLE
    TABLE --> INDEXER

    %% =========================
    %% DATA ACCESS
    %% =========================
    ADMIN --> META
    API --> META
    INGEST ==> OBJ
    INDEXER ==> OBJ
    INDEXER --> META
    INDEXER ==> VDB
    INDEXER ==> LEX

    RET --> VDB
    RET --> LEX

    %% =========================
    %% FAILURE / SCALING NOTES
    %% =========================
    F1[Failure Isolation:<br/>Ingestion failures do not block query serving]
    F2[Failure Isolation:<br/>Retrieval can degrade to lexical-only or vector-only]
    F3[Scaling:<br/>Stateless services scale horizontally]
    F4[Scaling:<br/>Indexes and databases scale by sharding / replication]
    F5[Scaling:<br/>Reasoning scales separately on GPU pools]

    MQ -.-> F1
    RET -.-> F2
    CORE -.-> F3
    DATA -.-> F4
    REASON -.-> F5
    
    ```

