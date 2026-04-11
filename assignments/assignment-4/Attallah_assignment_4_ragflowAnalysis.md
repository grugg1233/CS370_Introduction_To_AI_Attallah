
George Attallah, 
CS370-102 NJIT, 
gma35@njit.edu
--

### 1. Deep document understanding vs naive chunking (10 pts)
RAGFlow emphasizes layout-aware document parsing (tables, structure, metadata) through its DeepDoc engine and configurable PDF parsers.

Why does deep document understanding outperform fixed-size chunking in enterprise RAG? Discuss implications for:

- Retrieval fidelity
- Index design
- Preprocessing cost

### Answer 1) 

1. Retrieval Fidelity Analysis 

Deepdoc has multiple modes or pdf parsing including 
* OCR (optical character recoginition)
* TSR (Table structure recognition)
* DLR (Document layout recognition)
* Naive mode (pure text parsing for efficiency) 

**note**: you are still restricted to a per chunk content window 

lay-out aware document parsing allows chunking in prepocessing to be document structure aware (which can mean context aware). As opposed to fixed size (naive) chunking which results in a large amount of semantic loss meaning retrieval may require multiple queries to capture the full answer or lead to hallucinations due to context free 

The benefit for retrieval fidelity of deepdoc is that human made pdfs are often designed to be visually parsed and use certain strucutres like tables / images that interlay or seperate text. The seperations imposed by these structures can be semantically significant in the context of the text (which is actually a form of though seperation in human written text) is essential for correctly citing documents and pulling accurate context aware content from them.  

According to their docs
```
""
If no rerank model is selected, weighted keyword similarity will be combined with weighted vector cosine similarity.

If a rerank model is selected, weighted keyword similarity will be combined with weighted vector reranking score.
"" (https://ragflow.io/docs/run_retrieval_test) 
```

this is of course contrasted with a vanilla naive RAG which has no "keywords" in its corpa to check similarity against and unless configured will simply do a cos similarity look up which may lead to a significant amount of data loss or hallucinations as document sturcture informs where/when the sementaically rich content would appear in a docuemnt. 

Summary : 
* Preserves semantic boundaries (tables, sections, captions)
* Reduces context fragmentation
* Improves precision and recall
* Avoids hallucinations caused by incomplete chunks



2. Index Design Analysis: 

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

3. 

Of course deepdoc strategy is more computationally expensive than the naive approach as you must first run inference with a model to split the docuemtn into structure aware chunks while the naive approach just divide document by character count. 

deepdoc has an expensive upfront cost, but improves all downstream retrieval. 

### 2. Chunking strategy: template vs semantic (10 pts)
RAGFlow supports configurable chunking strategies rather than a single method.

Compare:

* Template-based chunking vs Embedding-driven semantic segmentation
  * Which one fails under:
    * Highly structured documents (e.g., financial reports)
    * Loosely structured corpora (e.g., chat logs)


### Answer 2)
The résumé is a very complicated kind of document. A résumé which is composed of unstructured text with various layouts could be resolved into structured data composed of nearly a hundred of fields. We haven't opened the parser yet, as we open the processing method after parsing procedure.


### 3. Hybrid retrieval architecture (10 pts)
RAGFlow combines lexical (BM25), vector similarity, and re-ranking.
Formally analyze why hybrid retrieval improves recall and precision. Provide concrete failure cases for:
Lexical-only
Vector-only
Hybrid (edge case)

### 4. Multi-stage retrieval pipeline (10 pts)
RAGFlow decomposes retrieval into candidate generation, re-ranking, and query refinement.
Why is a multi-stage pipeline superior to a single-pass ANN search? Discuss:
Recall vs latency trade-off
Cascading error propagation

### 5. Indexing strategy and storage backends (10 pts)
RAGFlow builds retrieval-optimized indexes rather than relying on generic storage, with support for switching between doc engines including Elasticsearch and Infinity.
Define design criteria for selecting a backend:
Elasticsearch-like hybrid store
Vector-native DB
Graph-augmented store
What workloads favor each?

### 6. Query understanding and reformulation (10 pts)
RAGFlow incorporates query rewriting and semantic gap handling in its pipeline via its multi-turn optimization feature.
Why is query transformation (e.g., expansion, decomposition) critical in RAG? Compare:
Static query to retrieval
Iterative query refinement (agent-driven)

### 7. Knowledge representation layer (10 pts)
RAGFlow can construct embeddings, metadata layers, and knowledge graphs.
Compare three representations:
Dense vector space
Relational schema
Knowledge graph
How does each affect:
Compositional reasoning
Retrieval explainability


### 8. Data ingestion pipeline architecture (10 pts)
RAGFlow provides an ingestion pipeline that converts heterogeneous data into indexed knowledge.
Design a robust ingestion system. Address:
Schema normalization across sources
Incremental indexing
Consistency vs throughput trade-offs

### 9. Memory design in RAG systems (10 pts)
RAGFlow introduces memory components for long-running interactions, with evolving support across v0.23 and v0.24.
Compare memory architectures:
Vector memory (semantic recall)
Structured memory (SQL/graph)
Episodic logs (temporal traces)


### 10. End-to-end system decomposition (10 pts)
RAGFlow spans ingestion, indexing, retrieval, reasoning, and serving (see system architecture).
Design a microservices architecture for RAGFlow. Specify:
Stateless vs stateful services
Scaling strategy per component
Failure isolation boundaries