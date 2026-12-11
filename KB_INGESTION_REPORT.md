# NEETra AI Knowledge Base Ingestion Report

Generated: 2026-12-11 12:39:03
Mode: **rebuild**
Index: `vectordb/neet_index`

## Summary

| Metric | Value |
|---|---|
| Files processed | 100 |
| Pages parsed | 1887 |
| Chunks created | 6326 |
| Chunks added | 6326 |
| Duplicates skipped | 0 |
| Chapters found | 79 |
| File-level failures | 0 |
| Page-level extraction warnings | 18 |
| Duration | 41 m 19 s |

## Chapters

The NCERT filename codes supplied subject and class metadata across the corpus.
Some Chemistry and Physics chapter titles could not be read cleanly from the PDF
text layer and are recorded as a partial heading or `Chapter N`; Biology Class 11/12
titles use the canonical code catalogue.

| Subject | Class | Chapter | File |
|---|---|---|---|
| Biology | 11 | The Living World | `kebo101.pdf` |
| Biology | 11 | Biological Classification | `kebo102.pdf` |
| Biology | 11 | Plant Kingdom | `kebo103.pdf` |
| Biology | 11 | Animal Kingdom | `kebo104.pdf` |
| Biology | 11 | Morphology of Flowering Plants | `kebo105.pdf` |
| Biology | 11 | Anatomy of Flowering Plants | `kebo106.pdf` |
| Biology | 11 | Structural Organisation in Animals | `kebo107.pdf` |
| Biology | 11 | Cell: The Unit of Life | `kebo108.pdf` |
| Biology | 11 | Biomolecules | `kebo109.pdf` |
| Biology | 11 | Cell Cycle and Cell Division | `kebo110.pdf` |
| Biology | 11 | Transport in Plants | `kebo111.pdf` |
| Biology | 11 | Mineral Nutrition | `kebo112.pdf` |
| Biology | 11 | Photosynthesis in Higher Plants | `kebo113.pdf` |
| Biology | 11 | Respiration in Plants | `kebo114.pdf` |
| Biology | 11 | Plant Growth and Development | `kebo115.pdf` |
| Biology | 11 | Digestion and Absorption | `kebo116.pdf` |
| Biology | 11 | Breathing and Exchange of Gases | `kebo117.pdf` |
| Biology | 11 | Body Fluids and Circulation | `kebo118.pdf` |
| Biology | 11 | Excretory Products and their Elimination | `kebo119.pdf` |
| Biology | 12 | Sexual Reproduction in Flowering Plants | `lebo101.pdf` |
| Biology | 12 | Human Reproduction | `lebo102.pdf` |
| Biology | 12 | Reproductive Health | `lebo103.pdf` |
| Biology | 12 | Principles of Inheritance and Variation | `lebo104.pdf` |
| Biology | 12 | Molecular Basis of Inheritance | `lebo105.pdf` |
| Biology | 12 | Genetic Information and Gene Expression | `lebo106.pdf` |
| Biology | 12 | Evolution | `lebo107.pdf` |
| Biology | 12 | Human Health and Disease | `lebo108.pdf` |
| Biology | 12 | Microbes in Human Welfare | `lebo109.pdf` |
| Biology | 12 | Biotechnology: Principles and Processes | `lebo110.pdf` |
| Biology | 12 | Biotechnology and Its Applications | `lebo111.pdf` |
| Biology | 12 | Organisms and Populations | `lebo112.pdf` |
| Biology | 12 | Ecosystem | `lebo113.pdf` |
| Chemistry | 11 | Some Basic Concepts of Chemistry | `kech101.pdf` |
| Chemistry | 11 | Chapter 2 | `kech102.pdf` |
| Chemistry | 11 | Chapter 3 | `kech103.pdf` |
| Chemistry | 11 | Chemical Bonding And | `kech104.pdf` |
| Chemistry | 11 | Chapter 5 | `kech105.pdf` |
| Chemistry | 11 | Equilibrium | `kech106.pdf` |
| Chemistry | 11 | Oxidation and Reduction Reactions | `kech201.pdf` |
| Chemistry | 11 | Eh Deoh Wr | `kech202.pdf` |
| Chemistry | 11 | Hydrocarbons | `kech203.pdf` |
| Chemistry | 12 | Chapter 1 | `lech101.pdf` |
| Chemistry | 12 | Chapter 2 | `lech102.pdf` |
| Chemistry | 12 | Chapter 3 | `lech103.pdf` |
| Chemistry | 12 | Chapter 4 | `lech104.pdf` |
| Chemistry | 12 | Chapter 5 | `lech105.pdf` |
| Chemistry | 12 | Chapter 1 | `lech201.pdf` |
| Chemistry | 12 | Ch Ohch C | `lech202.pdf` |
| Chemistry | 12 | Chapter 3 | `lech203.pdf` |
| Chemistry | 12 | Chapter 4 | `lech204.pdf` |
| Chemistry | 12 | Chapter 5 | `lech205.pdf` |
| Physics | 11 | Units and Measurement | `keph101.pdf` |
| Physics | 11 | Motion in a Straight Line | `keph102.pdf` |
| Physics | 11 | Motion in a Plane | `keph103.pdf` |
| Physics | 11 | Laws of Motion | `keph104.pdf` |
| Physics | 11 | Work, Energy and Power | `keph105.pdf` |
| Physics | 11 | Systems of Particles and Rotational Motion | `keph106.pdf` |
| Physics | 11 | Chapter 7 | `keph107.pdf` |
| Physics | 11 | Mechanical Properties of Solids | `keph201.pdf` |
| Physics | 11 | Mechanical Properties of Fluids | `keph202.pdf` |
| Physics | 11 | Thermal Properties of Matter | `keph203.pdf` |
| Physics | 11 | Thermodynamics | `keph204.pdf` |
| Physics | 11 | Kinetic Theory | `keph205.pdf` |
| Physics | 11 | Oscillations | `keph206.pdf` |
| Physics | 11 | Chapter 7 | `keph207.pdf` |
| Physics | 12 | Electric Charges | `leph101.pdf` |
| Physics | 12 | Electrostatic | `leph102.pdf` |
| Physics | 12 | Electricity | `leph103.pdf` |
| Physics | 12 | Moving Charges | `leph104.pdf` |
| Physics | 12 | Magnetism And | `leph105.pdf` |
| Physics | 12 | Electromagnetic | `leph106.pdf` |
| Physics | 12 | Alternating | `leph107.pdf` |
| Physics | 12 | Electromagnetic | `leph108.pdf` |
| Physics | 12 | Ray Optics | `leph201.pdf` |
| Physics | 12 | Wave Optics | `leph202.pdf` |
| Physics | 12 | Dual Nature Of | `leph203.pdf` |
| Physics | 12 | Chapter 4 | `leph204.pdf` |
| Physics | 12 | Chapter 5 | `leph205.pdf` |
| Physics | 12 | Semiconductor | `leph206.pdf` |

## Failures

PyPDF skipped 18 pages after token-stream or decompression safety limits. All 100
source files were processed; the skipped pages are excluded from the index. OCR was
not run.
