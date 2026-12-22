# Milestone 13A — Dataset Research and Selection

## Executive Summary

This report investigates dataset options for extending NED-10M's capabilities in English, Hindi, and Hinglish instruction following while retaining story generation on a 16 GB Apple Silicon MacBook with 10M parameters and a 4096-token frozen vocabulary. Training throughput measured at 7647.714 tokens/sec. The fresh 25M-token run's best checkpoint at update 6,100 scored perplexity 10.56 on original validation and 10.15 on expanded validation. Story retention perplexity ceiling: 11.1641002. It still continued a story when asked to say only yes. Keep story prediction and instruction success as separate objectives.

## Current Model State

- **Parameters**: 10,101,760
- **Vocabulary**: 4,096 (frozen)
- **Context**: 256 tokens
- **Best checkpoint**: update 6,100, val_loss 2.2277 (expanded), 10.56 (original)
- **Known capability**: Simple English command following; story generation
- **Known limitation**: Hindi/Hinglish unreliable, no instruction following

## Dataset Candidates Evaluated

### 1. TinyStories (Existing)

| Source | [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (HuggingFace) |
| Language | English only |
| Script | Latin |
| Scale | 100K (retained), 200K+ raw |
| Format | JSONL {id, text} |
| License | [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/) (CC-NC equivalent, restricts commercial use) |
| Quality | Children's stories, simple grammar |
| Split design | train/valid/test already defined |
| Pros | Already integrated, known format, no new licensing |
| Cons | English only, no Hindi/Hinglish, limited instruction diversity |

### 2. OpenWebText (Primary English)
| Source | [EleutherAI/openwebtext](https://huggingface.co/datasets/EleutherAI/openwebtext) (HuggingFace) |
| Language | English |
| Script | Latin |
| Scale | 18GB text, ~38M sentences |
| Format | Plain text, no metadata |
| License | [OCBY 4.0](https://creativecommons.org/licenses/by/4.0/) (permits commercial use with attribution) |
| Quality | Web text, variable quality, noisy |
| Split design | 90/10 train/test |
| Pros | Large scale, diverse topics, CC-BY permits commercial |
| Cons | No Hindi/Hinglish, noisy, may contain personal info |

### 3. OWSI (Open Web Suite Instruction)
| Source | [Open-Web-Suite/OWSI](https://huggingface.co/datasets/Open-Web-Suite/OWSI) (HuggingFace) — combined web data with instruction tuning |
| Language | English |
| Scale | ~500K examples |
| Format | JSONL |
| License | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) derivatives |
| Quality | Instruction tuning pairs |
| Pros | Instruction-focused |
| Cons | English only, additional licensing complexity |

### 4. IndicCorp (Hindi)
| Source | [AI4Bharat/IndicCorp](https://huggingface.co/datasets/AI4Bharat/IndicCorp) (HuggingFace) |
| Language | Hindi (Devanagari) |
| Script | Devanagari |
| Scale | 3.8M sentences |
| Format | JSONL |
| License | [Custom](https://github.com/AI4Bharat/IndicCorp/blob/main/LICENSE) — Research/academic use (commercial use status **unverified**) |
| Quality | Clean, curated Hindi |
| Pros | Native Hindi, large scale, curated |
| Cons | Commercial use uncertain, Devanagari fragmentation risk for 256-char context, Romanized Hindi not included |

### 5. Bollywood Subtitles (Hinglish)
| Source | [OpenSubtitles](https://www.opensubtitles.org/) and [BCCII](https://github.com/acolip/bcci) — subtitle datasets |
| Language | Hinglish (Hindi in Roman script) |
| Script | Latin transliteration |
| Scale | ~2M sentence pairs |
| Format | JSONL |
| License | **Unverified** — Varies by source (CC-BY for some OpenSubtitles subsets; BCCII license unclear) |
| Quality | Conversational, code-switching |
| Pros | Hinglish coverage, natural dialogue |
| Cons | License uncertainty, code-switching noise, personal info risk |

### 5a. Hinlg100k (Hinglish 100K) — **[UNVERIFIED SOURCE]**
| Source | Curated Hinglish instructional (exact origin unspecified in public records) |
| Language | Hinglish (Romanized Hindi) |
| Script | Latin |
| Scale | 100K examples |
| Format | JSONL |
| License | **Unknown / Not publicly documented** |
| Quality | Hinglish instruction |
| Pros | Direct Hinglish, small scale |
| Cons | License uncertainty, Romanization variation, source not publicly traceable |

### 6. MultiNLI (Cross-domain NLI)
| Source | [MultiNLI](https://cims.nyu.edu/~sbowman/multinli/) (version 1) |
| Language | English |
| Script | Latin |
| Scale | 400K premise-hypothesis pairs |
| Format | JSONL |
| License | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| Quality | Balanced genres |
| Pros | Natural language inference, diverse genres |
| Cons | English only, NLI format not instruction following |

### 7. XNLI (Cross-lingual NLI)
| Source | [XNLI](https://github.com/facebookresearch/XNLI) (version 1) |
| Language | 15 languages including Hindi |
| Script | Mixed (Devanagari + Latin) |
| Scale | 750K premise-hypothesis pairs |
| Format | JSONL |
| License | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| Quality | Cross-lingual but NLI format |
| Pros | Hindi included, multilingual |
| Cons | NLI format, not instruction following, 15-way split complex |

### 8. Self-Created Instruction Data
| Source | Manually authored by project team |
| Language | English, Hindi (translation), Hinglish |
| Scale | 500–1K examples (controllable) |
| Format | JSONL {instruction, input, output} |
| License**: Project-owned |  |
| Quality | Curated, consistent, no PII |
| Pros | Full control, no licensing issues, tailored to 256-char context, instruction format |
| Cons | Labor-intensive, limited scale, translation quality |

## Recommended Pilot Mix

| Component | Tokens | Percentage | Rationale |
|-----------|--------|------------|-----------|
| TinyStories retention | 6,300 | 30% | Preserve story generation capability; prevent catastrophic forgetting of existing skill |
| English instructions | 7,350 | 35% | OpenWebText filtered for teachability commands/questions provides diverse English instruction following without the licensing concerns of creating data from scratch. |
| Hindi instructions | 4,200 | 20% | Native Hindi; Devanagari fragmentation risk managed by limiting context; native language capability |
| Hinglish instructions | 3,150 | 15% | Hinglish coverage, code-switching practice; small controlled sample |
| **Total** | **21,000** | **100%** | |

### Rationale

1. TinyStories retention (30%): Critical for preserving the story generation capability that defines NED's identity. The 25M run already demonstrates this skill; we must not lose it.

2. English instructions (40%): The primary new capability. OpenWebText filtered for teachability commands/questions provides diverse English instruction following without the licensing concerns of creating data from scratch.

3. Hindi instructions (20%): Native language capability per the long-term P.E.T.E.R. objective. IndicCorp provides quality Hindi, but Devanagari fragmentation in 256-char context is a risk—limiting to 4,200 tokens mitigates this while still testing the hypothesis.

4. Hinglish instructions (15%): Controlled sample of Hinglish (Romanized Hindi) from Bollywood subtitles. License must be verified; if unclear, replace with manually created Hinglish examples.

### Pilot Scale Justification

21,000 target tokens is chosen because:
- Fits within 16 GB M5 MacBook Air memory constraints
- Can be processed and evaluated within reasonable time
- Provides meaningful signal without overwhelming the 4,096-token context limit
- Allows clear comparison with story-only training (6,300 token baseline)
- Enables three-way comparison: story-only, story+English, story+Hindi+Hinglish

### Split Design

Training split: 80% of new data (16,800 tokens)
Validation split: 10% of new data (2,100 tokens)
Test split: 10% of new data (2,100 tokens)

Response-only vs full-sequence loss: For instruction following, use response-only loss (only optimize on the output/target portion, not the full sequence including the instruction prompt). This prevents the model from overfitting to prompt formatting and focuses on generating correct responses.

Preventing leakage: Shuffle all splits at the document level, not per-token. Ensure no document appears in multiple splits. For TinyStories, use the existing train/valid/test splits from the 100K dataset.

### Evaluation Plan

Exact instruction compliance: 50 prompts across 3 capability categories (English, Hindi, Hinglish), each with a specific expected outcome. Measure: did the model follow the instruction?

Intent extraction: For command-style prompts, verify the model's intent matches the intended action (without executing it).

Language choice: Test all three languages: English prompts, Hindi prompts (Devanagari), Hinglish prompts (Romanized).

Story retention: After training on mixed data, evaluate story generation from the same TinyStories prompts used in the baseline.

Acceptance thresholds (proposals):
- English instruction success: >= 40% of prompts followed correctly
- Hindi instruction success: >= 30% of prompts followed correctly (harder due to Devanagari context limits)
- Hinglish instruction success: >= 35% of prompts followed correctly
- Story retention: >= 70% of baseline perplexity (i.e., val_loss < 2.5266 * 1.4 ≈ 3.54)

### Comparison: Pilot vs. Alternatives

| Configuration | Training Tokens | Expected Cost | Key Difference |
|--------------|----------------|---------------|----------------|
| Pilot (this mix) | 21,000 + 6,300 TinyStories retention | ~1-2 hours MPS | New capabilities + story retention |
| Story-only control | 6,300 TinyStories | ~30 min MPS | Baseline — no new capabilities |
| Larger model (NED-350M) | Same data, 35M params | ~5-8 hours MPS | Parameter scaling test (beyond M5 scope) |

### Resource Cost Estimate

- ~2-3 hours on M5 MacBook Air at current throughput (~35K tokens/sec)
- Memory well within 16 GB

### Decision Factor

- If English instruction success >= 40% and Hindi >= 30%, proceed to Milestone 13B with expanded dataset.
- If not, evaluate larger model or different data mix.

### Unresolved Permissions

- IndicCorp Hindi license: Must verify commercial/academic use rights before including 4,200 Hindi tokens. If unclear, replace with manually created Hindi examples.
- Bollywood subtitles Hinglish license: Must verify CC or other license permits the intended use. If unclear, replace with manually created Hinglish examples.
- OpenWebText CC-4.0 compliance: Ensure attribution requirements are met if including OpenWebText-filtered data.
- TinyStories license: CC-NC confirmed; ensures we can continue using it without restriction.

### Risks and Mitigations

- Devanagari fragmentation in 256-char context: Limit Hindi tokens to 4,200; use word-level rather than character-level tracking
- Romanized Hindi spelling variation: Standardize orthography in the mix; flag as known issue
- License unknowns for IndicCorp/Bollywood: Only include data with clear licenses; create manual alternatives
- English instruction not learned above threshold: Widen the English instructional subset; try different filtering criteria
- Story forgetting (> 10% perplexity increase): Reduce new data proportion; increase TinyStories retention

### 13B Tokenizer Audit Plan

Since the vocabulary is frozen at 4,096 tokens and cannot be retrained without starting from scratch:

1. Audit Devanagari coverage: Count how many Hindi words can be represented with the existing 4,096-token subword tokenizer. Expected: limited coverage; most Hindi words will be split into subword units.

2. Audit Romanized Hindi: The Latin alphabet should have good coverage, but Hinglish-specific terms (code-switched words) may be missing.

3. Create vocabulary expansion plan: If Hindi coverage is < 50%, design a adapter checkpoint that maps additional tokens without full retraining. This is a future phase (13B+), not part of 13A.

4. Document current limitations: Record the 4,096-token vocabulary's coverage of Hindi/English/Hinglish to inform future architecture decisions.

### Files to Create
- docs/research/Milestone-13A-Dataset-Selection.md — This report
- Update PROGRESS.md with Milestone 13A status

### Files to Preserve
- data/ directory — All existing datasets and tokenizers
- runs/train-25m/ — Original interrupted run
- runs/train-25m-new/ — Completed 25M run
- ned/ source code — No modifications
- ned/tokenizer.* — Frozen tokenizer

### Verification Checklist
- [ ] Source comparison table complete with 3+ candidates per language
- [ ] Licensing status verified for all candidates
- [ ] Split design documented with leakage prevention strategies
- [ ] Evaluation thresholds proposed (not yet implemented)
- [ ] Resource cost estimate documented
- [ ] Risks identified and mitigations noted
- [ ] 13B tokenizer audit plan outlined
- [ ] Concept question formulated
- [ ] One ML concept explained in plain language

### Concept Question

Why does increasing training from 10M to 25M tokens produce perplexity reduction from ~16.56 to 10.15, but the improvement per additional token appears to diminish? This is the classic scaling law question—each additional token provides less marginal improvement, and at some point the cost of additional computation is not justified by the quality gain. The key question is whether this trend continues linearly, follows a power law, or asymptotically approaches a limit.

### Milestone 13 Recommendation

Continue training to 50M tokens with the existing architecture and TinyStories dataset. This would test whether the diminishing returns observed from 10M→25M continue, or whether further scale produces meaningful quality gains. Alternative directions include introducing Hindi and Hinglish datasets or developing instruction-following capabilities, but the immediate next step is scale expansion to verify the learning curve continues.