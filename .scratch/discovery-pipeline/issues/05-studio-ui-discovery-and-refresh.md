# 05: Studio Web UI for Product Discovery & Collection Refresh

**GitHub Issue:** #22

**What to build:** Adds a "Discover from Web" workflow to the Vision Transfer Studio Web UI allowing users to enter a product name or search phrase, configure `top_n`, `Embedding Provider`, and collision handling, trigger discovery or one-click refresh on a curated `Collection`, and inspect ranked results with rank and score badges.

**Blocked by:** #20: On-Demand Collection Refresh & Discovery Provenance

**Status:** ready-for-agent

- [ ] Adds a "Discover from Web" form in the Studio Web UI supporting search phrase input, optional `collection_id`, `top_n`, `Embedding Provider` selector, and `if_exists` behavior
- [ ] Displays newly discovered items ordered by `discovery_rank` with `discovery_score` and `source_domain` indicators, and selects the curated `Collection` as active for immediate search
- [ ] Shows saved discovery provenance and a one-click "Refresh Collection" action on curated collections
- [ ] UI/API integration tests verify the served UI assets and end-to-end discovery/refresh API interactions from the browser client layer
