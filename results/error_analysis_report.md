# Error Analysis Report: Baseline vs Fine-Tuned `BAAI/bge-small-en-v1.5` vs BM25

- **Test queries analyzed**: 348 (from `test_queries.jsonl` against 675 documents)
- **Distinct queries inspected across error/improvement categories**: 35

## Aggregate Breakdown

- Queries improved (`Δ nDCG@10 > +0.02`): **152**
- Queries regressed (`Δ nDCG@10 < -0.02`): **100**
- Queries unchanged (`|Δ nDCG@10| <= 0.02`): **96**
- Jira-primary queries missing Recall@1 (FT): **81**
- Confluence-primary queries missing Recall@1 (FT): **27**
- Queries missing Recall@5 (FT): **50**
- Top-1 false positives with >=25% query token overlap (FT): **62**
- Queries where BM25 beats fine-tuned nDCG@10 by >0.05: **153**

## 1. Improved by Fine-Tuning

### `QTE_000173` (ambiguous | very_hard | CORE_004)
- **Query**: double charge dev-cluster (build 4.20.0-snapshot)
- **nDCG@10**: Base `0.083` -> FT `0.694` (Δ `+0.611`), BM25 `0.429` | Best grade>=2 rank: Base `#6` -> FT `#1`
- **Expected strong docs**: CONFLUENCE_000221 (ENG): Payments Webhook Handling > Idempotency and duplicate event deliveries; JIRA_000102 (SHOP-5318 | Resolved): Customers charged twice when payment provider retries webhook; JIRA_000186 (SHOP-1437 | Blocked): Webhook handler is not idempotent, double ledger entries
- **FT Top-1**: `JIRA_000102` (rel=3, score=0.5314, overlap=0.667) — JIRA_000102 (SHOP-5318 | Resolved): Customers charged twice when payment provider retries webhook
- **BM25 Top-1**: `JIRA_000186` (rel=2, score=19.2753) — JIRA_000186 (SHOP-1437 | Blocked): Webhook handler is not idempotent, double ledger entries

### `QTE_000118` (cross_document | hard | CORE_009)
- **Query**: which Jira ticket is behind the Mobile Release Troubleshooting section for checkout-service
- **nDCG@10**: Base `0.000` -> FT `0.603` (Δ `+0.603`), BM25 `0.000` | Best grade>=2 rank: Base `#12` -> FT `#2`
- **Expected strong docs**: CONFLUENCE_000019 (ENG): Mobile Release Troubleshooting > Crash on launch after an app update; JIRA_000273 (PAY-2963 | Resolved): Android app crashes at startup after update to 5.42
- **FT Top-1**: `CONFLUENCE_000037` (rel=0, score=0.4866, overlap=0.333) — CONFLUENCE_000037 (ENG): Checkout Service Error Handling - checkout-service > Known failure: NullPointerException during discount calculation (checkout-service)
- **BM25 Top-1**: `CONFLUENCE_000041` (rel=0, score=17.404) — CONFLUENCE_000041 (PMO): Release Planning Process - mobile-team > Scope decisions near code freeze (mobile-team)

### `QTE_000143` (cross_document | hard | CORE_055)
- **Query**: which Jira ticket is behind the Release Planning Process section for payouts-team
- **nDCG@10**: Base `0.358` -> FT `0.956` (Δ `+0.598`), BM25 `0.834` | Best grade>=2 rank: Base `#5` -> FT `#1`
- **Expected strong docs**: CONFLUENCE_000278 (PMO): Release Planning Process - payouts-team > Scope decisions near code freeze (payouts-team); JIRA_000315 (PM-8662 | Closed): [payouts-team] Release 4.43 scope reduction: defer new reporting module
- **FT Top-1**: `JIRA_000315` (rel=3, score=0.5074, overlap=0.75) — JIRA_000315 (PM-8662 | Closed): [payouts-team] Release 4.43 scope reduction: defer new reporting module
- **BM25 Top-1**: `CONFLUENCE_000278` (rel=2, score=32.7768) — CONFLUENCE_000278 (PMO): Release Planning Process - payouts-team > Scope decisions near code freeze (payouts-team)

### `QTE_000121` (symptom_based | medium | CORE_004)
- **Query**: custmoers say they got billed two times for one order on qa-02 (build 4.19.1)
- **nDCG@10**: Base `0.318` -> FT `0.871` (Δ `+0.552`), BM25 `0.000` | Best grade>=2 rank: Base `#10` -> FT `#1`
- **Expected strong docs**: CONFLUENCE_000187 (ENG): Payments Webhook Handling > Idempotency and duplicate event deliveries; JIRA_000015 (ORD-7211 | Done): Customers charged twice when payment provider retries webhook; JIRA_000290 (ORD-5231 | Closed): Webhook handler is not idempotent, double ledger entries
- **FT Top-1**: `JIRA_000015` (rel=3, score=0.5026, overlap=0.182) — JIRA_000015 (ORD-7211 | Done): Customers charged twice when payment provider retries webhook
- **BM25 Top-1**: `JIRA_000393` (rel=0, score=19.0187) — JIRA_000393 (SHOP-9035 | Done): [catalog-service] Deadlock detected when two workers update the same order

### `QTE_000243` (informal | hard | CORE_018)
- **Query**: hierarchy snapshot is stale or times out ios-lab
- **nDCG@10**: Base `0.115` -> FT `0.629` (Δ `+0.514`), BM25 `0.593` | Best grade>=2 rank: Base `#6` -> FT `#1`
- **Expected strong docs**: CONFLUENCE_000277 (MOBQA): Mobile Element Location Guide > Slow or inconsistent page source; JIRA_000121 (MOB-3124 | Done): getPageSource hangs on screens with continuous animation
- **FT Top-1**: `JIRA_000121` (rel=3, score=0.5083, overlap=0.571) — JIRA_000121 (MOB-3124 | Done): getPageSource hangs on screens with continuous animation
- **BM25 Top-1**: `JIRA_000121` (rel=3, score=14.4099) — JIRA_000121 (MOB-3124 | Done): getPageSource hangs on screens with continuous animation

### `QTE_000178` (informal | hard | CORE_009)
- **Query**: app closes immediately, new installs work orders-service
- **nDCG@10**: Base `0.067` -> FT `0.580` (Δ `+0.513`), BM25 `0.969` | Best grade>=2 rank: Base `#49` -> FT `#1`
- **Expected strong docs**: CONFLUENCE_000167 (ENG): Mobile Release Troubleshooting > Crash on launch after an app update; JIRA_000047 (SHOP-8454 | In Progress): Room migration missing for schema version bump; JIRA_000207 (SHOP-5068 | Resolved): Android app crashes at startup after update to 5.31
- **FT Top-1**: `JIRA_000207` (rel=3, score=0.4773, overlap=0.625) — JIRA_000207 (SHOP-5068 | Resolved): Android app crashes at startup after update to 5.31
- **BM25 Top-1**: `JIRA_000207` (rel=3, score=16.2842) — JIRA_000207 (SHOP-5068 | Resolved): Android app crashes at startup after update to 5.31

### `QTE_000206` (symptom_based | hard | CORE_025)
- **Query**: changes show up only after a refresh a few seconds later, qa-02 (build 4.19.1)
- **nDCG@10**: Base `0.185` -> FT `0.673` (Δ `+0.488`), BM25 `0.255` | Best grade>=2 rank: Base `#12` -> FT `#1`
- **Expected strong docs**: CONFLUENCE_000211 (BACKEND): Data Consistency Guidelines > Replica lag and read-after-write consistency; JIRA_000363 (API-2230 | Done): User sees old profile data right after update (replica lag)
- **FT Top-1**: `JIRA_000363` (rel=3, score=0.5107, overlap=0.444) — JIRA_000363 (API-2230 | Done): User sees old profile data right after update (replica lag)
- **BM25 Top-1**: `CONFLUENCE_000269` (rel=0, score=21.5473) — CONFLUENCE_000269 (ENG): Authentication Troubleshooting > 401 responses caused by token timing validation

### `QTE_000342` (context_based | very_hard | CORE_036)
- **Query**: reverting the change fixed it immediately data-platform
- **nDCG@10**: Base `0.000` -> FT `0.459` (Δ `+0.459`), BM25 `0.187` | Best grade>=2 rank: Base `#20` -> FT `#2`
- **Expected strong docs**: CONFLUENCE_000248 (SRE): Incident Postmortem: Latency Spike > Root cause and mitigation; JIRA_000058 (INC-5474 | Resolved): INC: p99 latency spike on data-platform after cache config rollout
- **FT Top-1**: `JIRA_000270` (rel=0, score=0.508, overlap=0.571) — JIRA_000270 (SRE-4367 | Done): [data-platform] INC: data-platform unavailable for 11 minutes after primary database failover
- **BM25 Top-1**: `CONFLUENCE_000035` (rel=0, score=10.3494) — CONFLUENCE_000035 (BACKEND): Data Consistency Guidelines > Replica lag and read-after-write consistency

## 2. Regressed After Fine-Tuning

### `QTE_000059` (vocabulary_variation | medium | CORE_036)
- **Query**: what follow up actions came out of the cache incident
- **nDCG@10**: Base `0.826` -> FT `0.093` (Δ `-0.733`), BM25 `0.451` | Best grade>=2 rank: Base `#1` -> FT `#3`
- **Expected strong docs**: CONFLUENCE_000011 (SRE): Incident Postmortem: Latency Spike - order-router > Root cause and mitigation (order-router); CONFLUENCE_000022 (SRE): Incident Postmortem: Latency Spike - metrics-pipeline > Root cause and mitigation (metrics-pipeline); CONFLUENCE_000079 (SRE): Incident Postmortem: Latency Spike > Root cause and mitigation
- **FT Top-1**: `CONFLUENCE_000139` (rel=0, score=0.4535, overlap=0.375) — CONFLUENCE_000139 (ENG): JVM Memory Troubleshooting > Heap growth and OOMKilled pods
- **BM25 Top-1**: `JIRA_000058` (rel=2, score=9.9185) — JIRA_000058 (INC-5474 | Resolved): INC: p99 latency spike on data-platform after cache config rollout

### `QTE_000033` (root_cause | easy | CORE_004)
- **Query**: what was the root cause of ORD-2762?
- **nDCG@10**: Base `0.654` -> FT `0.229` (Δ `-0.424`), BM25 `0.628` | Best grade>=2 rank: Base `#1` -> FT `#8`
- **Expected strong docs**: CONFLUENCE_000204 (ENG): Payments Webhook Handling > Idempotency and duplicate event deliveries; JIRA_000343 (ORD-2762 | Closed): Customers charged twice when payment provider retries webhook
- **FT Top-1**: `JIRA_000290` (rel=0, score=0.3356, overlap=0.143) — JIRA_000290 (ORD-5231 | Closed): Webhook handler is not idempotent, double ledger entries
- **BM25 Top-1**: `CONFLUENCE_000204` (rel=2, score=10.9334) — CONFLUENCE_000204 (ENG): Payments Webhook Handling > Idempotency and duplicate event deliveries

### `QTE_000035` (root_cause | hard | CORE_036)
- **Query**: why did latency spike after the cache change
- **nDCG@10**: Base `0.874` -> FT `0.494` (Δ `-0.380`), BM25 `0.895` | Best grade>=2 rank: Base `#1` -> FT `#4`
- **Expected strong docs**: CONFLUENCE_000011 (SRE): Incident Postmortem: Latency Spike - order-router > Root cause and mitigation (order-router); CONFLUENCE_000022 (SRE): Incident Postmortem: Latency Spike - metrics-pipeline > Root cause and mitigation (metrics-pipeline); CONFLUENCE_000079 (SRE): Incident Postmortem: Latency Spike > Root cause and mitigation
- **FT Top-1**: `JIRA_000261` (rel=0, score=0.6977, overlap=0.5) — JIRA_000261 (SRE-9367 | Open): Latency regression traced to cache eviction change
- **BM25 Top-1**: `JIRA_000218` (rel=3, score=15.5797) — JIRA_000218 (SRE-5209 | Closed): [order-router] INC: p99 latency spike on order-router after cache config rollout

### `QTE_000167` (cross_document | medium | CORE_045)
- **Query**: find the Confluence page that documents the resolution of ARCH-8863
- **nDCG@10**: Base `0.337` -> FT `0.000` (Δ `-0.337`), BM25 `1.000` | Best grade>=2 rank: Base `#1` -> FT `#12`
- **Expected strong docs**: CONFLUENCE_000233 (ARCH): API Contract Standards > Versioning and deprecation policy; JIRA_000075 (ARCH-8863 | Done): Technical decision: version public APIs in the URL path
- **FT Top-1**: `CONFLUENCE_000229` (rel=0, score=0.348, overlap=0.333) — CONFLUENCE_000229 (DEVOPS): SSO and OIDC Setup > Registering redirect URIs for a new environment
- **BM25 Top-1**: `CONFLUENCE_000233` (rel=3, score=9.6664) — CONFLUENCE_000233 (ARCH): API Contract Standards > Versioning and deprecation policy

### `QTE_000262` (root_cause | hard | CORE_036)
- **Query**: why did latency spike after the cache change in edge-proxy
- **nDCG@10**: Base `0.898` -> FT `0.610` (Δ `-0.288`), BM25 `0.831` | Best grade>=2 rank: Base `#1` -> FT `#2`
- **Expected strong docs**: CONFLUENCE_000079 (SRE): Incident Postmortem: Latency Spike > Root cause and mitigation; JIRA_000200 (INC-9353 | Done): INC: p99 latency spike on edge-proxy after cache config rollout
- **FT Top-1**: `JIRA_000311` (rel=0, score=0.8124, overlap=0.6) — JIRA_000311 (INC-9348 | Blocked): Latency regression traced to cache eviction change
- **BM25 Top-1**: `JIRA_000200` (rel=3, score=27.7786) — JIRA_000200 (INC-9353 | Done): INC: p99 latency spike on edge-proxy after cache config rollout

### `QTE_000127` (symptom_based | hard | CORE_055)
- **Query**: what got cut from the release, dev-cluster (build 4.20.0-snapshot)
- **nDCG@10**: Base `0.600` -> FT `0.312` (Δ `-0.288`), BM25 `0.778` | Best grade>=2 rank: Base `#2` -> FT `#3`
- **Expected strong docs**: CONFLUENCE_000278 (PMO): Release Planning Process - payouts-team > Scope decisions near code freeze (payouts-team); JIRA_000065 (PM-2877 | To Do): Release plan: reporting module slips to next train; JIRA_000315 (PM-8662 | Closed): [payouts-team] Release 4.43 scope reduction: defer new reporting module
- **FT Top-1**: `JIRA_000128` (rel=0, score=0.563, overlap=0.7) — JIRA_000128 (OPS-9682 | Done): Build cache miss on every pipeline run, installs take 9 minutes
- **BM25 Top-1**: `JIRA_000315` (rel=3, score=21.953) — JIRA_000315 (PM-8662 | Closed): [payouts-team] Release 4.43 scope reduction: defer new reporting module

### `QTE_000254` (root_cause | hard | CORE_036)
- **Query**: why did latency spike after the cache change in auth-service
- **nDCG@10**: Base `0.844` -> FT `0.562` (Δ `-0.282`), BM25 `0.873` | Best grade>=2 rank: Base `#1` -> FT `#2`
- **Expected strong docs**: CONFLUENCE_000194 (SRE): Incident Postmortem: Latency Spike > Root cause and mitigation; JIRA_000030 (SRE-3531 | Resolved): INC: p99 latency spike on auth-service after cache config rollout
- **FT Top-1**: `JIRA_000012` (rel=0, score=0.8087, overlap=0.6) — JIRA_000012 (SRE-5654 | Open): Latency regression traced to cache eviction change
- **BM25 Top-1**: `JIRA_000030` (rel=3, score=22.3844) — JIRA_000030 (SRE-3531 | Resolved): INC: p99 latency spike on auth-service after cache config rollout

### `QTE_000313` (ambiguous | very_hard | CORE_030)
- **Query**: ci slow uat-eu (build 4.18.7)
- **nDCG@10**: Base `0.645` -> FT `0.374` (Δ `-0.271`), BM25 `0.255` | Best grade>=2 rank: Base `#1` -> FT `#2`
- **Expected strong docs**: CONFLUENCE_000107 (DEVOPS): CI/CD Pipeline Configuration > Dependency caching; JIRA_000104 (OPS-7270 | Done): Build cache miss on every pipeline run, installs take 9 minutes
- **FT Top-1**: `JIRA_000200` (rel=0, score=0.5857, overlap=1.0) — JIRA_000200 (INC-9353 | Done): INC: p99 latency spike on edge-proxy after cache config rollout
- **BM25 Top-1**: `JIRA_000155` (rel=0, score=18.1291) — JIRA_000155 (PM-6359 | To Do): Release plan: reporting module slips to next train

## 3. Jira-Specific Retrieval Failures (FT Recall@1 = 0)

### `QTE_000022` (context_based | hard | CORE_025)
- **Query**: worse during bulk import jobs
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.000` | Best grade>=2 rank: Base `#21` -> FT `#21`
- **Expected strong docs**: CONFLUENCE_000035 (BACKEND): Data Consistency Guidelines > Replica lag and read-after-write consistency; CONFLUENCE_000173 (BACKEND): Data Consistency Guidelines - inventory-api > Replica lag and read-after-write consistency (inventory-api); CONFLUENCE_000184 (BACKEND): Data Consistency Guidelines - event-router > Replica lag and read-after-write consistency (event-router)
- **FT Top-1**: `CONFLUENCE_000272` (rel=0, score=0.4243, overlap=0.0) — CONFLUENCE_000272 (ENG): Reporting Service Performance Notes - orders-service > Slow exports and N+1 query patterns (orders-service)
- **BM25 Top-1**: `JIRA_000063` (rel=0, score=5.6833) — JIRA_000063 (MOB-8630 | Resolved): Devices intermittently drop to 'offline' during test runs

### `QTE_000031` (context_based | hard | CORE_050)
- **Query**: it always dies at about the same test count, smoke-suite
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.361` | Best grade>=2 rank: Base `#11` -> FT `#15`
- **Expected strong docs**: CONFLUENCE_000191 (QA): Test Runner Troubleshooting > Resource leaks in long runs; JIRA_000257 (TST-7126 | Resolved): Test runner process dies after about 380 test cases (file descriptor leak)
- **FT Top-1**: `CONFLUENCE_000076` (rel=0, score=0.6412, overlap=0.556) — CONFLUENCE_000076 (QA): Test Automation Standards - smoke-suite > Eliminating flaky UI tests (smoke-suite)
- **BM25 Top-1**: `JIRA_000110` (rel=0, score=17.7323) — JIRA_000110 (QA-9851 | Closed): [smoke-suite] Parallel test execution causes collisions on shared test accounts

### `QTE_000039` (cross_document | hard | CORE_050)
- **Query**: which Jira ticket is behind the Test Runner Troubleshooting section for smoke-suite
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.500` | Best grade>=2 rank: Base `#37` -> FT `#12`
- **Expected strong docs**: CONFLUENCE_000191 (QA): Test Runner Troubleshooting > Resource leaks in long runs; JIRA_000257 (TST-7126 | Resolved): Test runner process dies after about 380 test cases (file descriptor leak)
- **FT Top-1**: `CONFLUENCE_000076` (rel=0, score=0.6026, overlap=0.417) — CONFLUENCE_000076 (QA): Test Automation Standards - smoke-suite > Eliminating flaky UI tests (smoke-suite)
- **BM25 Top-1**: `CONFLUENCE_000088` (rel=0, score=19.4977) — CONFLUENCE_000088 (QA): Release Validation Checklist - smoke-suite > Verifying that the correct build is under test (smoke-suite)

### `QTE_000043` (context_based | hard | CORE_004)
- **Query**: it only happens when the provider is slow to get our response on prod-eu (build 4.18.2)
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.508` | Best grade>=2 rank: Base `#95` -> FT `#25`
- **Expected strong docs**: CONFLUENCE_000204 (ENG): Payments Webhook Handling > Idempotency and duplicate event deliveries; JIRA_000343 (ORD-2762 | Closed): Customers charged twice when payment provider retries webhook
- **FT Top-1**: `CONFLUENCE_000259` (rel=0, score=0.5289, overlap=0.273) — CONFLUENCE_000259 (BACKEND): Rate Limiting Policy > Handling 429 Too Many Requests
- **BM25 Top-1**: `CONFLUENCE_000204` (rel=2, score=18.2828) — CONFLUENCE_000204 (ENG): Payments Webhook Handling > Idempotency and duplicate event deliveries

### `QTE_000064` (root_cause | easy | CORE_009)
- **Query**: what was the root cause of PAY-8686?
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.671` | Best grade>=2 rank: Base `#22` -> FT `#43`
- **Expected strong docs**: CONFLUENCE_000146 (ENG): Mobile Release Troubleshooting > Crash on launch after an app update; JIRA_000103 (PAY-8686 | Resolved): Android app crashes at startup after update to 5.54
- **FT Top-1**: `JIRA_000269` (rel=0, score=0.4126, overlap=0.429) — JIRA_000269 (ORD-3755 | Closed): [notification-service] Customers charged twice when payment provider retries webhook
- **BM25 Top-1**: `CONFLUENCE_000146` (rel=2, score=11.9781) — CONFLUENCE_000146 (ENG): Mobile Release Troubleshooting > Crash on launch after an app update

### `QTE_000075` (context_based | hard | CORE_004)
- **Query**: it only happens when the provider is slow to get our response on prod-sa (build 4.16.4)
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.229` | Best grade>=2 rank: Base `#53` -> FT `#14`
- **Expected strong docs**: CONFLUENCE_000032 (ENG): Payments Webhook Handling - notification-service > Idempotency and duplicate event deliveries (notification-service); JIRA_000269 (ORD-3755 | Closed): [notification-service] Customers charged twice when payment provider retries webhook
- **FT Top-1**: `JIRA_000231` (rel=0, score=0.4982, overlap=0.273) — JIRA_000231 (SRE-5727 | Open): Rebalance storm after enabling autoscaling for consumers
- **BM25 Top-1**: `JIRA_000159` (rel=0, score=18.6601) — JIRA_000159 (DEVX-8353 | Done): Blue-green cutover blocked, green stack health check returns 404

## 4. Confluence-Specific Retrieval Failures (FT Recall@1 = 0)

### `QTE_000105` (cross_document | medium | CORE_030)
- **Query**: find the Confluence page that documents the resolution of DEVX-4904
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.603` | Best grade>=2 rank: Base `#226` -> FT `#24`
- **Expected strong docs**: CONFLUENCE_000115 (DEVOPS): CI/CD Pipeline Configuration - config-service > Dependency caching (config-service); JIRA_000170 (DEVX-4904 | Done): [config-service] Build cache miss on every pipeline run, installs take 9 minutes
- **FT Top-1**: `CONFLUENCE_000103` (rel=0, score=0.4168, overlap=0.333) — CONFLUENCE_000103 (DEVOPS): Telemetry SDK Integration Guide - build-runner > Initialisation order and flushing (build-runner)
- **BM25 Top-1**: `JIRA_000183` (rel=0, score=12.1337) — JIRA_000183 (DEVX-1275 | To Do): Cache key includes commit sha so it never matches

### `QTE_000112` (cross_document | medium | CORE_036)
- **Query**: find the Confluence page that documents the resolution of INC-5474
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.731` | Best grade>=2 rank: Base `#352` -> FT `#512`
- **Expected strong docs**: CONFLUENCE_000248 (SRE): Incident Postmortem: Latency Spike > Root cause and mitigation; JIRA_000058 (INC-5474 | Resolved): INC: p99 latency spike on data-platform after cache config rollout
- **FT Top-1**: `JIRA_000050` (rel=0, score=0.3451, overlap=0.222) — JIRA_000050 (REL-8184 | Done): Release plan: reporting module slips to next train
- **BM25 Top-1**: `JIRA_000058` (rel=2, score=9.9632) — JIRA_000058 (INC-5474 | Resolved): INC: p99 latency spike on data-platform after cache config rollout

### `QTE_000116` (cross_document | medium | CORE_055)
- **Query**: find the Confluence page that documents the resolution of PM-8662
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.665` | Best grade>=2 rank: Base `#15` -> FT `#19`
- **Expected strong docs**: CONFLUENCE_000278 (PMO): Release Planning Process - payouts-team > Scope decisions near code freeze (payouts-team); JIRA_000315 (PM-8662 | Closed): [payouts-team] Release 4.43 scope reduction: defer new reporting module
- **FT Top-1**: `CONFLUENCE_000102` (rel=0, score=0.3295, overlap=0.375) — CONFLUENCE_000102 (QA): Test Environment Setup > Resetting and seeding the regression environment
- **BM25 Top-1**: `JIRA_000065` (rel=0, score=13.6243) — JIRA_000065 (PM-2877 | To Do): Release plan: reporting module slips to next train

### `QTE_000126` (cross_document | medium | CORE_018)
- **Query**: find the Confluence page that documents the resolution of MOB-9229
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.665` | Best grade>=2 rank: Base `#39` -> FT `#14`
- **Expected strong docs**: CONFLUENCE_000164 (MOBQA): Mobile Element Location Guide > Slow or inconsistent page source; JIRA_000011 (MOB-9229 | Resolved): getPageSource hangs on screens with continuous animation
- **FT Top-1**: `JIRA_000097` (rel=0, score=0.4292, overlap=0.444) — JIRA_000097 (MOB-7426 | Done): Idle timeout waiting for UI to settle in UiAutomator2
- **BM25 Top-1**: `JIRA_000372` (rel=0, score=14.7387) — JIRA_000372 (MOB-8382 | Blocked): Idle timeout waiting for UI to settle in UiAutomator2

### `QTE_000138` (cross_document | medium | CORE_050)
- **Query**: find the Confluence page that documents the resolution of TST-5685
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `1.000` | Best grade>=2 rank: Base `#72` -> FT `#138`
- **Expected strong docs**: CONFLUENCE_000158 (QA): Test Runner Troubleshooting - e2e-runner > Resource leaks in long runs (e2e-runner); JIRA_000268 (TST-5685 | Closed): [e2e-runner] Test runner process dies after about 766 test cases (file descriptor leak)
- **FT Top-1**: `CONFLUENCE_000253` (rel=0, score=0.3756, overlap=0.222) — CONFLUENCE_000253 (BACKEND): Service-to-Service Networking Notes > ECONNRESET and keep-alive timeouts
- **BM25 Top-1**: `CONFLUENCE_000158` (rel=3, score=9.8712) — CONFLUENCE_000158 (QA): Test Runner Troubleshooting - e2e-runner > Resource leaks in long runs (e2e-runner)

### `QTE_000148` (cross_document | medium | CORE_004)
- **Query**: find the Confluence page that documents the resolution of ORD-2831
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.665` | Best grade>=2 rank: Base `#83` -> FT `#51`
- **Expected strong docs**: CONFLUENCE_000010 (ENG): Payments Webhook Handling - catalog-service > Idempotency and duplicate event deliveries (catalog-service); JIRA_000206 (ORD-2831 | Resolved): [catalog-service] Customers charged twice when payment provider retries webhook
- **FT Top-1**: `CONFLUENCE_000102` (rel=0, score=0.3586, overlap=0.333) — CONFLUENCE_000102 (QA): Test Environment Setup > Resetting and seeding the regression environment
- **BM25 Top-1**: `CONFLUENCE_000097` (rel=0, score=10.191) — CONFLUENCE_000097 (ENG): Order Service Persistence Notes > Lazy loading errors in API responses

## 5. Semantic Matches Missed in Top-5 (FT Recall@5 = 0)

### `QTE_000022` (context_based | hard | CORE_025)
- **Query**: worse during bulk import jobs
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.000` | Best grade>=2 rank: Base `#21` -> FT `#21`
- **Expected strong docs**: CONFLUENCE_000035 (BACKEND): Data Consistency Guidelines > Replica lag and read-after-write consistency; CONFLUENCE_000173 (BACKEND): Data Consistency Guidelines - inventory-api > Replica lag and read-after-write consistency (inventory-api); CONFLUENCE_000184 (BACKEND): Data Consistency Guidelines - event-router > Replica lag and read-after-write consistency (event-router)
- **FT Top-1**: `CONFLUENCE_000272` (rel=0, score=0.4243, overlap=0.0) — CONFLUENCE_000272 (ENG): Reporting Service Performance Notes - orders-service > Slow exports and N+1 query patterns (orders-service)
- **BM25 Top-1**: `JIRA_000063` (rel=0, score=5.6833) — JIRA_000063 (MOB-8630 | Resolved): Devices intermittently drop to 'offline' during test runs

### `QTE_000031` (context_based | hard | CORE_050)
- **Query**: it always dies at about the same test count, smoke-suite
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.361` | Best grade>=2 rank: Base `#11` -> FT `#15`
- **Expected strong docs**: CONFLUENCE_000191 (QA): Test Runner Troubleshooting > Resource leaks in long runs; JIRA_000257 (TST-7126 | Resolved): Test runner process dies after about 380 test cases (file descriptor leak)
- **FT Top-1**: `CONFLUENCE_000076` (rel=0, score=0.6412, overlap=0.556) — CONFLUENCE_000076 (QA): Test Automation Standards - smoke-suite > Eliminating flaky UI tests (smoke-suite)
- **BM25 Top-1**: `JIRA_000110` (rel=0, score=17.7323) — JIRA_000110 (QA-9851 | Closed): [smoke-suite] Parallel test execution causes collisions on shared test accounts

### `QTE_000039` (cross_document | hard | CORE_050)
- **Query**: which Jira ticket is behind the Test Runner Troubleshooting section for smoke-suite
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.500` | Best grade>=2 rank: Base `#37` -> FT `#12`
- **Expected strong docs**: CONFLUENCE_000191 (QA): Test Runner Troubleshooting > Resource leaks in long runs; JIRA_000257 (TST-7126 | Resolved): Test runner process dies after about 380 test cases (file descriptor leak)
- **FT Top-1**: `CONFLUENCE_000076` (rel=0, score=0.6026, overlap=0.417) — CONFLUENCE_000076 (QA): Test Automation Standards - smoke-suite > Eliminating flaky UI tests (smoke-suite)
- **BM25 Top-1**: `CONFLUENCE_000088` (rel=0, score=19.4977) — CONFLUENCE_000088 (QA): Release Validation Checklist - smoke-suite > Verifying that the correct build is under test (smoke-suite)

### `QTE_000043` (context_based | hard | CORE_004)
- **Query**: it only happens when the provider is slow to get our response on prod-eu (build 4.18.2)
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.508` | Best grade>=2 rank: Base `#95` -> FT `#25`
- **Expected strong docs**: CONFLUENCE_000204 (ENG): Payments Webhook Handling > Idempotency and duplicate event deliveries; JIRA_000343 (ORD-2762 | Closed): Customers charged twice when payment provider retries webhook
- **FT Top-1**: `CONFLUENCE_000259` (rel=0, score=0.5289, overlap=0.273) — CONFLUENCE_000259 (BACKEND): Rate Limiting Policy > Handling 429 Too Many Requests
- **BM25 Top-1**: `CONFLUENCE_000204` (rel=2, score=18.2828) — CONFLUENCE_000204 (ENG): Payments Webhook Handling > Idempotency and duplicate event deliveries

### `QTE_000064` (root_cause | easy | CORE_009)
- **Query**: what was the root cause of PAY-8686?
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.671` | Best grade>=2 rank: Base `#22` -> FT `#43`
- **Expected strong docs**: CONFLUENCE_000146 (ENG): Mobile Release Troubleshooting > Crash on launch after an app update; JIRA_000103 (PAY-8686 | Resolved): Android app crashes at startup after update to 5.54
- **FT Top-1**: `JIRA_000269` (rel=0, score=0.4126, overlap=0.429) — JIRA_000269 (ORD-3755 | Closed): [notification-service] Customers charged twice when payment provider retries webhook
- **BM25 Top-1**: `CONFLUENCE_000146` (rel=2, score=11.9781) — CONFLUENCE_000146 (ENG): Mobile Release Troubleshooting > Crash on launch after an app update

### `QTE_000075` (context_based | hard | CORE_004)
- **Query**: it only happens when the provider is slow to get our response on prod-sa (build 4.16.4)
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.229` | Best grade>=2 rank: Base `#53` -> FT `#14`
- **Expected strong docs**: CONFLUENCE_000032 (ENG): Payments Webhook Handling - notification-service > Idempotency and duplicate event deliveries (notification-service); JIRA_000269 (ORD-3755 | Closed): [notification-service] Customers charged twice when payment provider retries webhook
- **FT Top-1**: `JIRA_000231` (rel=0, score=0.4982, overlap=0.273) — JIRA_000231 (SRE-5727 | Open): Rebalance storm after enabling autoscaling for consumers
- **BM25 Top-1**: `JIRA_000159` (rel=0, score=18.6601) — JIRA_000159 (DEVX-8353 | Done): Blue-green cutover blocked, green stack health check returns 404

## 6. False Positives Caused by Similar Wording (Top-1 Irrelevant w/ High Overlap)

### `QTE_000313` (ambiguous | very_hard | CORE_030)
- **Query**: ci slow uat-eu (build 4.18.7)
- **nDCG@10**: Base `0.645` -> FT `0.374` (Δ `-0.271`), BM25 `0.255` | Best grade>=2 rank: Base `#1` -> FT `#2`
- **Expected strong docs**: CONFLUENCE_000107 (DEVOPS): CI/CD Pipeline Configuration > Dependency caching; JIRA_000104 (OPS-7270 | Done): Build cache miss on every pipeline run, installs take 9 minutes
- **FT Top-1**: `JIRA_000200` (rel=0, score=0.5857, overlap=1.0) — JIRA_000200 (INC-9353 | Done): INC: p99 latency spike on edge-proxy after cache config rollout
- **BM25 Top-1**: `JIRA_000155` (rel=0, score=18.1291) — JIRA_000155 (PM-6359 | To Do): Release plan: reporting module slips to next train

### `QTE_000312` (ambiguous | very_hard | CORE_050)
- **Query**: runner crash staging-us (build 4.19.0-rc1)
- **nDCG@10**: Base `0.290` -> FT `0.583` (Δ `+0.292`), BM25 `0.484` | Best grade>=2 rank: Base `#5` -> FT `#2`
- **Expected strong docs**: CONFLUENCE_000158 (QA): Test Runner Troubleshooting - e2e-runner > Resource leaks in long runs (e2e-runner); JIRA_000268 (TST-5685 | Closed): [e2e-runner] Test runner process dies after about 766 test cases (file descriptor leak)
- **FT Top-1**: `CONFLUENCE_000146` (rel=0, score=0.4878, overlap=0.8) — CONFLUENCE_000146 (ENG): Mobile Release Troubleshooting > Crash on launch after an app update
- **BM25 Top-1**: `CONFLUENCE_000146` (rel=0, score=19.2437) — CONFLUENCE_000146 (ENG): Mobile Release Troubleshooting > Crash on launch after an app update

### `QTE_000089` (context_based | hard | CORE_036)
- **Query**: started right after a configuration rollout on dev-cluster (build 4.20.0-snapshot)
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.753` | Best grade>=2 rank: Base `#11` -> FT `#13`
- **Expected strong docs**: CONFLUENCE_000248 (SRE): Incident Postmortem: Latency Spike > Root cause and mitigation; JIRA_000058 (INC-5474 | Resolved): INC: p99 latency spike on data-platform after cache config rollout
- **FT Top-1**: `JIRA_000351` (rel=0, score=0.5423, overlap=0.778) — JIRA_000351 (OPS-7587 | Done): [deploy-orchestrator] Updated ConfigMap value not visible in running pods
- **BM25 Top-1**: `JIRA_000058` (rel=3, score=24.6535) — JIRA_000058 (INC-5474 | Resolved): INC: p99 latency spike on data-platform after cache config rollout

### `QTE_000127` (symptom_based | hard | CORE_055)
- **Query**: what got cut from the release, dev-cluster (build 4.20.0-snapshot)
- **nDCG@10**: Base `0.600` -> FT `0.312` (Δ `-0.288`), BM25 `0.778` | Best grade>=2 rank: Base `#2` -> FT `#3`
- **Expected strong docs**: CONFLUENCE_000278 (PMO): Release Planning Process - payouts-team > Scope decisions near code freeze (payouts-team); JIRA_000065 (PM-2877 | To Do): Release plan: reporting module slips to next train; JIRA_000315 (PM-8662 | Closed): [payouts-team] Release 4.43 scope reduction: defer new reporting module
- **FT Top-1**: `JIRA_000128` (rel=0, score=0.563, overlap=0.7) — JIRA_000128 (OPS-9682 | Done): Build cache miss on every pipeline run, installs take 9 minutes
- **BM25 Top-1**: `JIRA_000315` (rel=3, score=21.953) — JIRA_000315 (PM-8662 | Closed): [payouts-team] Release 4.43 scope reduction: defer new reporting module

### `QTE_000032` (root_cause | medium | CORE_030)
- **Query**: what is wrong with a cache key based on the commit sha in config-service
- **nDCG@10**: Base `0.661` -> FT `0.661` (Δ `+0.000`), BM25 `0.924` | Best grade>=2 rank: Base `#2` -> FT `#2`
- **Expected strong docs**: CONFLUENCE_000115 (DEVOPS): CI/CD Pipeline Configuration - config-service > Dependency caching (config-service); JIRA_000170 (DEVX-4904 | Done): [config-service] Build cache miss on every pipeline run, installs take 9 minutes
- **FT Top-1**: `JIRA_000183` (rel=0, score=0.6335, overlap=0.636) — JIRA_000183 (DEVX-1275 | To Do): Cache key includes commit sha so it never matches
- **BM25 Top-1**: `JIRA_000170` (rel=3, score=24.7462) — JIRA_000170 (DEVX-4904 | Done): [config-service] Build cache miss on every pipeline run, installs take 9 minutes

### `QTE_000187` (solution_based | hard | CORE_036)
- **Query**: what did we do to recover from the cache eviction regression
- **nDCG@10**: Base `0.099` -> FT `0.014` (Δ `-0.085`), BM25 `0.141` | Best grade>=2 rank: Base `#5` -> FT `#21`
- **Expected strong docs**: CONFLUENCE_000011 (SRE): Incident Postmortem: Latency Spike - order-router > Root cause and mitigation (order-router); CONFLUENCE_000022 (SRE): Incident Postmortem: Latency Spike - metrics-pipeline > Root cause and mitigation (metrics-pipeline); CONFLUENCE_000079 (SRE): Incident Postmortem: Latency Spike > Root cause and mitigation
- **FT Top-1**: `JIRA_000261` (rel=0, score=0.538, overlap=0.625) — JIRA_000261 (SRE-9367 | Open): Latency regression traced to cache eviction change
- **BM25 Top-1**: `CONFLUENCE_000139` (rel=0, score=17.3957) — CONFLUENCE_000139 (ENG): JVM Memory Troubleshooting > Heap growth and OOMKilled pods

## 7. Cases Where BM25 Outperforms Fine-Tuned Embeddings

### `QTE_000138` (cross_document | medium | CORE_050)
- **Query**: find the Confluence page that documents the resolution of TST-5685
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `1.000` | Best grade>=2 rank: Base `#72` -> FT `#138`
- **Expected strong docs**: CONFLUENCE_000158 (QA): Test Runner Troubleshooting - e2e-runner > Resource leaks in long runs (e2e-runner); JIRA_000268 (TST-5685 | Closed): [e2e-runner] Test runner process dies after about 766 test cases (file descriptor leak)
- **FT Top-1**: `CONFLUENCE_000253` (rel=0, score=0.3756, overlap=0.222) — CONFLUENCE_000253 (BACKEND): Service-to-Service Networking Notes > ECONNRESET and keep-alive timeouts
- **BM25 Top-1**: `CONFLUENCE_000158` (rel=3, score=9.8712) — CONFLUENCE_000158 (QA): Test Runner Troubleshooting - e2e-runner > Resource leaks in long runs (e2e-runner)

### `QTE_000167` (cross_document | medium | CORE_045)
- **Query**: find the Confluence page that documents the resolution of ARCH-8863
- **nDCG@10**: Base `0.337` -> FT `0.000` (Δ `-0.337`), BM25 `1.000` | Best grade>=2 rank: Base `#1` -> FT `#12`
- **Expected strong docs**: CONFLUENCE_000233 (ARCH): API Contract Standards > Versioning and deprecation policy; JIRA_000075 (ARCH-8863 | Done): Technical decision: version public APIs in the URL path
- **FT Top-1**: `CONFLUENCE_000229` (rel=0, score=0.348, overlap=0.333) — CONFLUENCE_000229 (DEVOPS): SSO and OIDC Setup > Registering redirect URIs for a new environment
- **BM25 Top-1**: `CONFLUENCE_000233` (rel=3, score=9.6664) — CONFLUENCE_000233 (ARCH): API Contract Standards > Versioning and deprecation policy

### `QTE_000256` (cross_document | medium | CORE_025)
- **Query**: find the Confluence page that documents the resolution of API-9019
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `1.000` | Best grade>=2 rank: Base `#234` -> FT `#28`
- **Expected strong docs**: CONFLUENCE_000184 (BACKEND): Data Consistency Guidelines - event-router > Replica lag and read-after-write consistency (event-router); JIRA_000392 (API-9019 | Closed): [event-router] User sees old profile data right after update (replica lag)
- **FT Top-1**: `CONFLUENCE_000253` (rel=0, score=0.3907, overlap=0.333) — CONFLUENCE_000253 (BACKEND): Service-to-Service Networking Notes > ECONNRESET and keep-alive timeouts
- **BM25 Top-1**: `CONFLUENCE_000184` (rel=3, score=11.6483) — CONFLUENCE_000184 (BACKEND): Data Consistency Guidelines - event-router > Replica lag and read-after-write consistency (event-router)

### `QTE_000158` (context_based | very_hard | CORE_030)
- **Query**: runners are fresh containers every time config-service
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.919` | Best grade>=2 rank: Base `#18` -> FT `#16`
- **Expected strong docs**: CONFLUENCE_000115 (DEVOPS): CI/CD Pipeline Configuration - config-service > Dependency caching (config-service); JIRA_000170 (DEVX-4904 | Done): [config-service] Build cache miss on every pipeline run, installs take 9 minutes; JIRA_000183 (DEVX-1275 | To Do): Cache key includes commit sha so it never matches
- **FT Top-1**: `JIRA_000303` (rel=0, score=0.485, overlap=0.25) — JIRA_000303 (DEVX-1886 | Resolved): Updated ConfigMap value not visible in running pods
- **BM25 Top-1**: `JIRA_000170` (rel=3, score=15.1644) — JIRA_000170 (DEVX-4904 | Done): [config-service] Build cache miss on every pipeline run, installs take 9 minutes

### `QTE_000009` (cross_document | medium | CORE_055)
- **Query**: find the Confluence page that documents the resolution of REL-1148
- **nDCG@10**: Base `0.000` -> FT `0.228` (Δ `+0.228`), BM25 `1.000` | Best grade>=2 rank: Base `#11` -> FT `#10`
- **Expected strong docs**: CONFLUENCE_000050 (PMO): Release Planning Process > Scope decisions near code freeze; JIRA_000071 (REL-1148 | Done): Release 4.53 scope reduction: defer new reporting module
- **FT Top-1**: `JIRA_000050` (rel=0, score=0.3842, overlap=0.333) — JIRA_000050 (REL-8184 | Done): Release plan: reporting module slips to next train
- **BM25 Top-1**: `CONFLUENCE_000050` (rel=3, score=11.416) — CONFLUENCE_000050 (PMO): Release Planning Process > Scope decisions near code freeze

### `QTE_000089` (context_based | hard | CORE_036)
- **Query**: started right after a configuration rollout on dev-cluster (build 4.20.0-snapshot)
- **nDCG@10**: Base `0.000` -> FT `0.000` (Δ `+0.000`), BM25 `0.753` | Best grade>=2 rank: Base `#11` -> FT `#13`
- **Expected strong docs**: CONFLUENCE_000248 (SRE): Incident Postmortem: Latency Spike > Root cause and mitigation; JIRA_000058 (INC-5474 | Resolved): INC: p99 latency spike on data-platform after cache config rollout
- **FT Top-1**: `JIRA_000351` (rel=0, score=0.5423, overlap=0.778) — JIRA_000351 (OPS-7587 | Done): [deploy-orchestrator] Updated ConfigMap value not visible in running pods
- **BM25 Top-1**: `JIRA_000058` (rel=3, score=24.6535) — JIRA_000058 (INC-5474 | Resolved): INC: p99 latency spike on data-platform after cache config rollout
