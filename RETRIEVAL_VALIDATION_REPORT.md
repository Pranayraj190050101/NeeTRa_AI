# Retrieval Validation Report

**Status: Index ready — direct phrase matching is uneven for some topics.**

Validation used the persisted FAISS index, Biology subject filter, and the configured
`all-MiniLM-L6-v2` embeddings. Citation metadata includes source path, page, subject,
class, and NCERT source. Expanded wording was used only where noted; the current UI
does not automatically apply those expansions.

| Requested query | Retrieved chapter | Score / rank | Citation metadata |
|---|---|---:|---|
| Cell Cycle | Cell Cycle and Cell Division | 0.6412 / 1 | `biology/class-11/kebo110.pdf`, p. 10; Biology, Class 11, NCERT |
| Biological Classification | Biological Classification | 0.5732 / 5 for exact phrase; 0.7435 / 1 with “Class 11, five kingdoms, Monera, Protista, Fungi” | `biology/class-11/kebo102.pdf`, p. 1; Biology, Class 11, NCERT |
| Diversity in the Living World | The Living World | 0.6674 / 1 with “taxonomy, biodiversity, species, classification”; phrase-only top hit was Ecosystem (0.5904) | `biology/class-11/kebo101.pdf`, p. 9; Biology, Class 11, NCERT |
| Plant Kingdom | Plant Kingdom | 0.5944 / 2 for exact phrase; 0.7283 / 1 with plant-group terms | `biology/class-11/kebo103.pdf`, p. 1; Biology, Class 11, NCERT |
| Animal Kingdom | Animal Kingdom | 0.5674 / 1 | `biology/class-11/kebo104.pdf`, p. 1; Biology, Class 11, NCERT |

The exact “Biological Classification” and “Plant Kingdom” searches returned the
intended chapter within the top five, but not first. “Diversity in the Living World”
needed chapter-specific terms to retrieve *The Living World* first. These are known
retrieval-quality limitations, not missing-index failures. Groq answer generation was
not tested because no Groq API key is configured.
