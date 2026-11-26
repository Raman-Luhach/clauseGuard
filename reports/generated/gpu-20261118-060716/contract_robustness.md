# Robustness: contract (contract-legal-bert-r8-s13-20261118-030838)

## Perturbations

Validation units the model already got right (200), perturbed and passed through the normal cleaning. Share still fully correct:

| perturbation | still correct |
|---|---|
| all_caps | 100.0% |
| pdf_line_wrap | 100.0% |
| clause_numbering | 96.0% |
| extra_whitespace | 100.0% |
| typos | 88.0% |

## Hand-written cases

**paraphrase**: 92% pass
- ✓ This Agreement is governed by the laws of the State of New York, without regard to its conflict of laws principles.  → got ['contract:governing_law']
- ✓ Neither party may transfer this Agreement to a third party without the other party's written approval.  → got ['contract:anti_assignment']
- ✓ During the term and for two years thereafter, Consultant shall not engage in any business that competes with the Company.  → got ['contract:non_compete']
- ✓ Either party may terminate this Agreement at any time, for any reason, upon thirty days' written notice.  → got ['contract:termination_for_convenience']
- ✓ This Agreement shall automatically renew for successive one-year periods unless either party gives notice of non-renewal.  → got ['contract:notice_period_to_terminate_renewal', 'contract:renewal_term']
- ✓ In no event shall either party's total liability exceed the fees paid in the twelve months preceding the claim.  → got ['contract:cap_on_liability', 'contract:uncapped_liability']
- ✓ Licensee shall maintain commercial general liability insurance of at least $1,000,000 per occurrence.  → got ['contract:insurance']
- ✓ Company may audit Distributor's books and records relating to the Products upon reasonable notice.  → got ['contract:audit_rights']
- ✓ Distributor shall be the exclusive distributor of the Products in the Territory.  → got ['contract:exclusivity']
- ✗ All intellectual property created by Contractor in performing the Services shall be the sole property of the Company.  → got nothing
- ✓ Customer shall purchase a minimum of 10,000 units in each calendar year of the Term.  → got ['contract:minimum_commitment']
- ✓ During the Term, neither party shall solicit or hire any employee of the other party.  → got ['contract:no_solicit_of_employees']

**neutral**: 100% pass
- ✓ The parties have executed this Agreement as of the date first written above.  → got nothing
- ✓ Headings are for convenience only and do not affect the interpretation of this Agreement.  → got nothing
- ✓ Notices shall be delivered by email to the addresses set out in Schedule A.  → got nothing
- ✓ This Agreement may be executed in counterparts, each of which is an original.  → got nothing

## Unrelated text

0 risky flags in 208 words of news-style text (0.0 per 1,000 words); low-coverage note shown: True.

## Very long document

53,008 words (2,032 units) analysed in 14.87 s.
