# Robustness: tos (tos-deberta-s13-20261118-023704)

## Perturbations

Validation units the model already got right (186), perturbed and passed through the normal cleaning. Share still fully correct:

| perturbation | still correct |
|---|---|
| all_caps | 100.0% |
| pdf_line_wrap | 100.0% |
| clause_numbering | 95.7% |
| extra_whitespace | 100.0% |
| typos | 82.8% |

## Hand-written cases

**paraphrase**: 75% pass
- ✓ We reserve the right to shut down your profile whenever we see fit, with no warning.  → got ['tos:unilateral_termination']
- ✓ Your access to the platform may be revoked at our discretion and without prior notification.  → got ['tos:unilateral_termination']
- ✗ This agreement may be amended by us from time to time, and continuing to use the app means you accept the amended version.  → got nothing
- ✓ We can update these terms at any moment and the new version applies as soon as it is posted.  → got ['tos:unilateral_change']
- ✗ We are not responsible for any loss of data, profits or business that results from your use of the app.  → got nothing
- ✓ In no event shall our total liability to you exceed one hundred dollars.  → got ['tos:limitation_of_liability']
- ✓ Any claim between you and us will be settled by final and binding arbitration instead of in court.  → got ['tos:arbitration']
- ✗ You give up your right to take part in a class action against the company.  → got nothing
- ✓ These terms shall be interpreted in accordance with the laws of Ireland.  → got ['tos:choice_of_law', 'tos:jurisdiction']
- ✓ You agree that the courts of London have exclusive jurisdiction over any dispute arising from these terms.  → got ['tos:jurisdiction']
- ✓ We may delete any material you upload if we believe it breaks these rules.  → got ['tos:content_removal', 'tos:unilateral_termination']
- ✓ By accessing or browsing the site you accept these terms in full.  → got ['tos:contract_by_using']

**neutral**: 100% pass
- ✓ Thank you for choosing our photo sharing app.  → got nothing
- ✓ These terms explain how you can share pictures with your friends and family.  → got nothing
- ✓ If you have questions about your order, please email our support team.  → got nothing
- ✓ You can change your profile picture at any time from the settings page.  → got nothing
- ✓ Our offices are closed on public holidays.  → got nothing

## Unrelated text

0 risky flags in 208 words of news-style text (0.0 per 1,000 words); low-coverage note shown: True.

## Very long document

52,626 words (2,744 units) analysed in 37.2 s.
