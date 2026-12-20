# Milestone 13A · Dataset research and selection

Work in ~/ned-lm only. Read AGENTS.md, README.md, PROGRESS.md, the 11C and 12 evaluation reports, and the current preparation, tokenizer and loader code. Inspect Git status before editing. Preserve existing work. Leave P.E.T.E.R untouched.

## Decision to make

Which small, auditable dataset mix should we test first to help NED follow simple English, Hindi and Hinglish instructions while retaining story generation on a 16 GB M5 MacBook Air?

NED has 10,101,760 parameters, a frozen 4,096-token vocabulary and a 256-token context. The fresh 25M-token run's best checkpoint at update 6,100 scored perplexity 10.56 on original validation and 10.15 on expanded validation. It still continued a story when asked to say only yes. Keep story prediction and instruction success as separate objectives.

## Research tasks

1. Browse primary dataset cards, licenses and papers. Compare at least two credible candidates per priority language or explain documented gaps. Include natural dialogue, task-oriented commands, short question answering and code-switching. Distinguish native, translated and synthetic examples. Include original, manually authored examples as an alternative.
2. For each source record direct links, revision if available, provenance, license and upstream restrictions, intended uses, language and script, record format, scale, possible personal information, quality risks and split design. Label unknowns. Exclude unclear training rights from the recommended mix. Do not infer rights from public availability.
3. Rank candidates by task relevance, licensing confidence, review effort, conversational quality and likely fit in 256 tokens. Treat token counts and storage as estimates until measured. Flag possible Devanagari fragmentation and Romanized Hindi spelling variation for 13B.
4. Propose a small pilot mix by target tokens with percentages totaling 100. Include a TinyStories retention component and a matched story-only control. Explain sampling, role boundaries, response-only versus full-sequence loss, repeated examples and how to prevent conversation, template and translation leakage across splits.
5. Define a held-out evaluation plan for exact instruction compliance, intent and argument extraction, language choice and story retention. Include English, Hindi and Hinglish example prompts with expected answers. Use fictional commands and never execute them. Propose measurable acceptance thresholds and label them as proposals.
6. Compare this pilot with more story-only training and a larger model. Estimate resource costs using observed throughput ranges and explicit assumptions. Recommend one next experiment, explain what could change the decision and list unresolved permissions.

## Deliverables and limits

Write docs/research/Milestone-13A-Dataset-Selection.md and a short PROGRESS.md handover. Include a source comparison table, selected and rejected candidates, risks and a 13B tokenizer audit plan. Verify links and calculations. Follow AGENTS.md checks and report commands, exit codes and limitations. Explain one ML concept in plain language and ask one concept question.

Research only. Do not download corpora, upload files, change source code, retrain a tokenizer, run training, evaluate the reserved test set, modify checkpoints, install dependencies or push. Stop after the research report. If browsing is unavailable, identify unverified claims and leave selection provisional.
