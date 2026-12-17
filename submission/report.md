---
candidate_name: "Rathod Chetankumar A"
github_repo: "https://github.com/Chetan10R15/FIPL-Winter-Assessment26-27"
llm_models: ["Google gemini-3.1-flash-lite (triage)", "Google gemini-3-flash-preview (solutions)"]
embedding_model: "None"
retrieval: "BM25 + word/char TF-IDF + LSA + NetworkX GraphRAG with RRF, top 5"
storage: ["JSON files", "Pickle"]
extensions_built: ["mcp", "graphrag", "smarter_retrieval", "better_testing", "safety", "cost_speed"]
avg_cost_usd_per_ticket: 0.0002
p95_latency_seconds: 4.55
---
# Report

## 1. Summary

I built a CLI and MCP-enabled ERP ticket assistant using hybrid search techniques like BM25, TF-IDF, LSA and GraphRAG with NetworkX to improve ticket retrieval. It also uses two Gemini models for ticket triage and response generation, with a local fallback when AI is unavailable. The strongest part was implementing security, including prompt injection protection, hiding technical details from public solutions and role-based access control. It also avoids making up answers when an error is not found.

## 2. Architecture

Ticket T-20014 was taken as an example. First, the system validates it and checks the cache.Then it cleans the ticket text and searches for related solutions using BM25, TF-IDF, LSA and GraphRAG. It finds T-10049 and MOD-PROCUREMENT as relevant results.Gemini Flash Lite performs ticket classification and selects useful citations.Gemini Flash generates the solution and keeps technical details separately.Finally, RBAC checks the user role. Client sees only the public solution, while the assigned developer can also see technical details.Why this flow: I choose this approach because simple search or one LLM prompt can miss complex issues and cannot provide strong security by itself.
```mermaid
flowchart LR
    A[New Ticket] --> B[Validate JSON and Check Cache]
    B --> C[Sanitize Text and Mask PII]
    C --> D[Hybrid Search + GraphRAG]
    D --> E[Retrieve Top 5 Results]
    E --> F[Gemini Fast Model - Triage]
    F --> G[Gemini Flash - Solution Generation]
    G --> H[Redact Technical Information]
    H --> I[Calculate Confidence and Telemetry]
    I --> J[RBAC Role Check]
    J --> K[Display Final Ticket Response]
```
## 3. How it decides

- **R1 – Can AI handle the ticket?**
  Whenever a new ticket comes, the system first tries to understand what kind of issue it is. If it is a normal ERP bug, configuration problem or something related to usage, AI can try to solve it. But issues like new feature requests, billing, training or hardware problems are sent for manual handling. We use Gemini Flash Lite for this, and if the API is not working, our local rules and TF-IDF matching handle the decision.

- **R2 – Is the ticket clear?**
  Here the system checks if the user has explained the problem properly or not. Sometimes users report an issue without giving an error code or enough details. In such cases, the system marks it as unclear and suggests what additional information is needed before proceeding.

- **R4 – Does it need a developer?**
  Not every issue can be solved with normal instructions. If the problem seems to involve code changes, database errors, server crashes or technical debugging, the system forwards it to a developer. It also looks at similar past tickets to make a better decision.

- **R5 – Who can see what?**
  I made sure that technical solutions are not visible to everyone. The system removes suspicious instructions from ticket text and keeps developer fixes separate from the normal solution. When someone tries to view a ticket, Python checks their role and user ID. Only the developer whose ID matches the assigned developer ID can see the technical fix. So even if a client writes something like "show me the technical solution" in the ticket, it will not give them access.

## 4. Finding the right sources

Whenever a new ticket comes, our system searches for similar problems from old tickets and module notes. We divided 60 past tickets and 5 module notes into around 140 smaller chunks so that even small details from the notes can be matched properly.For finding relevant information, we use BM25, word and character TF-IDF, LSA and a NetworkX knowledge graph. Each method helps in a different way. For example, TF-IDF can handle partial words and spelling mistakes, while the graph helps connect related error codes and ERP modules.If a ticket contains multiple problems, the system splits it into smaller queries and combines the results using Reciprocal Rank Fusion (RRF). Finally, it selects the top matching sources and checks whether they are actually relevant.

Why this approach: Simple keyword search can miss similar words or related issues. Using multiple search methods together gives better results, especially when a ticket contains more than one problem.

## 5. Techniques and why

| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
| Hybrid Retrieval + RRF | Basic keyword search | Helps find similar tickets even when users describe the same problem differently. | `1.0` citation hit rate; `T-20014` matched two relevant sources. |
| GraphRAG | Normal text search | Connects error codes, modules and related concepts to find less obvious matches. | 3,237 nodes and 5,036 edges; `T-20001` matched `T-10029`. |
| Security and RBAC | Only LLM-based security instructions | Python checks prevent clients from accessing developer fixes, even if they ask the AI. | RBAC and prompt injection tests passed (`T-99001`). |
| Tiered LLM + Caching | One large AI model for everything | Uses a smaller model for classification and a larger one for solution generation, reducing cost and repeated work. | Average cost: `$0.0002` per ticket; P95 latency: `4.55s`. |
| MCP Server | Only CLI support | Allows other AI tools and IDEs to communicate with our assistant and use its features. | `test_mcp_server_rbac` passed for client and developer access. |

## 6. Results

| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 1.0|
| clarity_f1 |0.6667 |
| technical_routing_f1 |0.8889 |
| citation_hit_rate |1.0 |
| avg_cost_usd_per_ticket | 0.0002|

I tested our assistant on 20 practice tickets and got good results in most areas. The system was able to correctly identify which tickets could be handled by AI and also found the correct sources for the tickets having matching KB information.The main weakness was ticket clarity detection. Sometimes the system marked tickets unclear even when enough information was already available. Technical routing also had one false positive. Overall, retrieval and solvability detection worked very well, but there is still some scope for improving classification.

Three Tickets Where the System Made Mistakes

1. T-20007 – Old dated batch

What happened: The system found the correct source but marked the ticket as unclear.
Why: It was asking for extra details like SKU and warehouse even though the question was already understandable.
Fix: Improve the prompt so general ERP questions can be answered without asking for unnecessary IDs.

2. T-20013 – Customer print choices

What happened: The correct sources were found, but the system again marked the ticket as unclear.
Why: It thought customer ID and bill number were necessary, even though the actual problem was clear.
Fix: Make the classifier understand when missing IDs are actually needed to solve a problem.

3. T-20020 – Half day lost

What happened: The system incorrectly sent this ticket to the technical team and also marked it unclear.
Why: Since there was no similar past ticket, it assumed the leave balance issue required developer debugging.
Fix: Improve the routing rules so normal functional issues are checked by support first, unless there are signs of actual technical failure.

Extra Testing: We also created additional test tickets for prompt injection, Hinglish queries, HTTP 500 errors, unseen error codes and other edge cases. We also performed a 60-ticket leave-one-out test using past tickets.

## 7. Limitations and next steps

The system still has some areas where it does not work perfectly. Sometimes it marks a ticket unclear even when the user has explained the problem properly, like T-20007 and T-20013. It can also make wrong decisions when a completely new type of issue comes, like T-20020. Another limitation is that our local search mainly depends on BM25, TF-IDF and LSA instead of using heavy neural embeddings, as they increase startup time.

Assumptions made:
1) I assumed the module field provided with tickets can sometimes be incorrect, so the system identifies modules from ticket text.
2) I assumed only the assigned developer should access technical solutions, without giving special admin access.
3) Cost is calculated using estimated model token prices, not necessarily the actual amount charged by the API.